"""Autoware planning simulator 에서 국민대 지도 주행 시험: 시작 위치·목표를 lanelet 이름으로 지정해
/initialpose 발행 → 경로 설정 → (선택) 자율주행 시작.

sv 컨테이너에서 planning_simulator 실행 중에:
    python3 sonata/map/tools/psim_route.py --start gate_fwd --goal bukak_bwd [--engage]
"""
import argparse
import math
import subprocess
import time

import yaml
import lanelet2
from lanelet2.io import Origin
from lanelet2.projection import UtmProjector

ap = argparse.ArgumentParser()
ap.add_argument("--map", default="/root/autoware_data/maps/Kookmin/")
ap.add_argument("--start", default="gate_fwd")
ap.add_argument("--goal", default="bukak_bwd")
ap.add_argument("--engage", action="store_true")
a = ap.parse_args()

o = yaml.safe_load(open(a.map + "map_projector_info.yaml"))["map_origin"]
m, _ = lanelet2.io.loadRobust(a.map + "lanelet2_map.osm", UtmProjector(Origin(o["latitude"], o["longitude"])))
ll = {l.attributes["name"]: l for l in m.laneletLayer}


def pose(name, i):
    c = ll[name].centerline
    p, q = (c[i], c[i + 1]) if i >= 0 else (c[i - 1], c[i])
    x, y = (c[i].x, c[i].y)
    yaw = math.atan2(q.y - p.y, q.x - p.x)
    return x, y, yaw


def quat(yaw):
    return "{x: 0.0, y: 0.0, z: %.6f, w: %.6f}" % (math.sin(yaw / 2), math.cos(yaw / 2))


def ros2(*args, timeout=30):
    r = subprocess.run(["timeout", str(timeout), "ros2", *args], capture_output=True, text=True)
    return r.stdout + r.stderr


sx, sy, syaw = pose(a.start, 3)
gx, gy, gyaw = pose(a.goal, -10)   # 끝에서 ~20 m 앞 (차량 footprint 가 lanelet 밖으로 나가면 거부됨)
cov = "[" + ",".join(["0.25" if i in (0, 7) else ("0.07" if i == 35 else "0") for i in range(36)]) + "]"
init = ("{header: {frame_id: map}, pose: {pose: {position: {x: %.3f, y: %.3f, z: 0.0}, orientation: %s}, covariance: %s}}"
        % (sx, sy, quat(syaw), cov))
print("start", a.start, (round(sx, 1), round(sy, 1)), "goal", a.goal, (round(gx, 1), round(gy, 1)))
ros2("topic", "pub", "--once", "/initialpose", "geometry_msgs/msg/PoseWithCovarianceStamped", init)
time.sleep(5)
ros2("service", "call", "/api/routing/clear_route", "autoware_adapi_v1_msgs/srv/ClearRoute")
goal = ("{header: {frame_id: map}, option: {allow_goal_modification: true}, "
        "goal: {position: {x: %.3f, y: %.3f, z: 0.0}, orientation: %s}, waypoints: []}" % (gx, gy, quat(gyaw)))
out = ros2("service", "call", "/api/routing/set_route_points", "autoware_adapi_v1_msgs/srv/SetRoutePoints", goal)
print("route:", "success=True" in out and "OK" or out.strip()[-300:])
time.sleep(5)
if a.engage:
    out = ros2("service", "call", "/api/operation_mode/change_to_autonomous",
               "autoware_adapi_v1_msgs/srv/ChangeOperationMode")
    print("engage:", "success=True" in out and "OK" or out.strip()[-300:])
