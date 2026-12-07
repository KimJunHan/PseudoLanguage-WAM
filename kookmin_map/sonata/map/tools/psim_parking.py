"""planning simulator 지하주차장 주차 시험 (Kookmin_parking 지도).
진입 lanelet 시작점에서 출발 → 주차면(parking_space) 하나를 목표로 경로 설정 → 자율주행 → 도착/정지까지 기록.
    python3 sonata/map/tools/psim_parking.py [--space N | --near X Y] [--empty] [--engage] [--sec 300] [--log logs/park1.csv]
목표 자세: 주차면 선분의 중점, 방향은 통로 쪽 끝 → 안쪽(전면 주차)."""
import argparse, math, subprocess, time, csv, yaml, numpy as np, lanelet2
from lanelet2.io import Origin
from lanelet2.projection import UtmProjector
ap = argparse.ArgumentParser()
ap.add_argument("--map", default="/root/autoware_data/maps/Kookmin_parking/")
ap.add_argument("--reverse_in", action="store_true", help="후진 주차(차 앞이 통로 쪽): 주차면 출차 lanelet(add_stall_exits.py)로 다시 출발할 수 있게");
ap.add_argument("--floor", help="층 지도(Kookmin_campus_garage)에서 이 층(B1/B2/B3) 주차면만 목표 후보로");
ap.add_argument("--start", default="entry_0"); ap.add_argument("--space", type=int); ap.add_argument("--near", type=float, nargs=2)
ap.add_argument("--empty", action="store_true", help="빈 칸만 후보"); ap.add_argument("--engage", action="store_true")
ap.add_argument("--goal_lanelet", help="주차면 대신 이 lanelet 끝 20 m 앞을 목표로 (예: 주차장 → 교내 출차 r7a_fwd)")
ap.add_argument("--layers", action="store_true", help="지도 레이어 관리자(ros/map_layer_manager.py)를 거쳐 경로 요청: /sv/set_route_points (목표 층을 먼저 실음)")
ap.add_argument("--no_init", action="store_true", help="/initialpose 생략: 지금 위치에서 출발 (주차 후 출차 시험)")
ap.add_argument("--pullout", action="store_true", help="출차 1단계: 주차면에서 통로 차선 위(약 9 m, --goal_lanelet 까지 경로가 있는 곳)로 빠져나오기. "
                "Autoware 주차 계획기는 주차장 안 목표만 풀 수 있어 교내 목표로 바로 경로를 주면 주차 모드에서 멈춤")
ap.add_argument("--sec", type=float, default=300); ap.add_argument("--stuck", type=int, default=120, help="이 시간(s) 동안 정지하면 중단 (차선→주차 전환 대기 포함)"); ap.add_argument("--wheel_base", type=float, default=2.79); ap.add_argument("--front_oh", type=float, default=1.0); ap.add_argument("--rear_oh", type=float, default=1.1); ap.add_argument("--log", default="")
a = ap.parse_args()
o = yaml.safe_load(open(a.map + "map_projector_info.yaml"))["map_origin"]
m, _ = lanelet2.io.loadRobust(a.map + "lanelet2_map.osm", UtmProjector(Origin(o["latitude"], o["longitude"])))
ll = {l.attributes["name"]: l for l in m.laneletLayer}
sp = [l for l in m.lineStringLayer if l.attributes["type"] == "parking_space"]
if a.empty: sp = [l for l in sp if l.attributes["occupied"] == "0"]
if a.floor: sp = [l for l in sp if "floor" in l.attributes and l.attributes["floor"] == a.floor]
c = ll[a.start].centerline; p0, p1 = c[3], c[4]; sx, sy, sz, syaw = p0.x, p0.y, p0.z, math.atan2(p1.y - p0.y, p1.x - p0.x)
if a.goal_lanelet:
    cg = ll[a.goal_lanelet].centerline; P_ = np.array([[p.x, p.y, p.z] for p in cg]); s_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P_[:, :2], axis=0), axis=1))]
    i_ = int(np.searchsorted(s_, max(0.0, s_[-1] - 20.0))); i_ = min(i_, len(P_) - 2)
    class _G: pass
    g = _G(); g.id = a.goal_lanelet; g.attributes = {"occupied": "-"}
    _p0, _p1 = cg[i_], cg[i_ + 1]
    g.__dict__.update(_pts=(_p0, _p1))
elif a.space is not None: g = sp[a.space]
else:
    ref = a.near if a.near else (ll["entry_" + str(max(int(k.split("_")[1]) for k in ll if k.startswith("entry")))].centerline[-1].x,
                                 ll["entry_" + str(max(int(k.split("_")[1]) for k in ll if k.startswith("entry")))].centerline[-1].y)
    g = min(sp, key=lambda l: math.hypot((l[0].x + l[1].x) / 2 - ref[0], (l[0].y + l[1].y) / 2 - ref[1]))
if a.goal_lanelet:
    gx, gy, gz = _p0.x, _p0.y, _p0.z; gyaw = math.atan2(_p1.y - _p0.y, _p1.x - _p0.x)
else:
    gx, gy, gz = (g[0].x + g[1].x) / 2, (g[0].y + g[1].y) / 2, (g[0].z + g[1].z) / 2; gyaw = math.atan2(g[1].y - g[0].y, g[1].x - g[0].x)
    if a.reverse_in: gyaw += math.pi
# Autoware 목표 = base_link(뒷차축). 차체 중심이 칸 중심에 오도록 뒤로 (wheel_base + front_overhang - rear_overhang)/2 (sample_vehicle 2.79, 1.0, 1.1)
off = 0.0 if a.goal_lanelet else (a.wheel_base + a.front_oh - a.rear_oh) / 2; gx -= off * math.cos(gyaw); gy -= off * math.sin(gyaw)
if a.pullout:
    import rclpy as _r
    from nav_msgs.msg import Odometry as _O
    _r.init(); _n = _r.create_node("pullout_pose"); _E = {}
    _n.create_subscription(_O, "/localization/kinematic_state", lambda m_: _E.update(x=m_.pose.pose.position.x, y=m_.pose.pose.position.y), 1)
    _t = time.time()
    while "x" not in _E and time.time() - _t < 10: _r.spin_once(_n, timeout_sec=0.2)
    _n.destroy_node(); _r.shutdown(); ex_, ey_ = _E["x"], _E["y"]; sx, sy, sz = ex_, ey_, 0.0
    tr_ = lanelet2.traffic_rules.create(lanelet2.traffic_rules.Locations.Germany, lanelet2.traffic_rules.Participants.Vehicle)
    G_ = lanelet2.routing.RoutingGraph(m, tr_); best = None
    _ep = lanelet2.core.BasicPoint2d(ex_, ey_)
    starts_ = [l_ for l_ in m.laneletLayer if lanelet2.geometry.distance(l_.polygon2d(), _ep) < 3.0]
    print("출차 시작 후보 lanelet:", [l_.attributes["name"] for l_ in starts_], flush=True)
    for nm_, l_ in ll.items():
        if not nm_.startswith("aisle") or G_.getRoute(l_, ll[a.goal_lanelet]) is None: continue
        if any(G_.shortestPath(s_, l_) is None for s_ in starts_ if s_.id != l_.id): continue   # 어느 근처 차선에서 시작해도 닿는 곳
        c_ = l_.centerline
        for k_ in range(len(c_) - 1):
            d_ = math.hypot(c_[k_].x - ex_, c_[k_].y - ey_)
            if 7.0 <= d_ <= 13.0 and (best is None or abs(d_ - 9.0) < best[0]):
                best = (abs(d_ - 9.0), nm_, c_[k_], c_[k_ + 1])
    if best is None: raise SystemExit("출차 지점을 찾지 못함 (7–13 m 안 통로 차선)")
    _, nm_, p0_, p1_ = best; gx, gy, gz = p0_.x, p0_.y, p0_.z; gyaw = math.atan2(p1_.y - p0_.y, p1_.x - p0_.x)
    g.id = f"pullout→{nm_}"
q = lambda y: "{x: 0.0, y: 0.0, z: %.6f, w: %.6f}" % (math.sin(y / 2), math.cos(y / 2))
def ros2(*args, timeout=30):
    r = subprocess.run(["timeout", str(timeout), "ros2", *args], capture_output=True, text=True); return r.stdout + r.stderr
print(f"start {'(현재 위치)' if a.no_init else a.start} ({sx:.1f},{sy:.1f},{sz:.1f})  goal parking_space id {g.id} occupied={g.attributes['occupied']} ({gx:.1f},{gy:.1f},{gz:.1f}) yaw {math.degrees(gyaw):.0f}°", flush=True)
cov = "[" + ",".join(["0.25" if i in (0, 7) else ("0.07" if i == 35 else "0") for i in range(36)]) + "]"
if not a.no_init:
    ros2("topic", "pub", "--once", "/initialpose", "geometry_msgs/msg/PoseWithCovarianceStamped",
         "{header: {frame_id: map}, pose: {pose: {position: {x: %.3f, y: %.3f, z: %.3f}, orientation: %s}, covariance: %s}}" % (sx, sy, sz, q(syaw), cov))
    time.sleep(5)
ros2("service", "call", "/api/routing/clear_route", "autoware_adapi_v1_msgs/srv/ClearRoute")
out = ros2("service", "call", "/sv/set_route_points" if a.layers else "/api/routing/set_route_points", "autoware_adapi_v1_msgs/srv/SetRoutePoints",
           "{header: {frame_id: %s}, option: {allow_goal_modification: false}, goal: {position: {x: %.3f, y: %.3f, z: %.3f}, orientation: %s}, waypoints: []}" % (("map#" + a.floor) if (a.layers and a.floor) else "map", gx, gy, gz, q(gyaw)))
ok = "success=True" in out; print("route:", "OK" if ok else out.strip()[-400:], flush=True)
if not (ok and a.engage): raise SystemExit
for _try in range(6):                                  # 경로 설정 직후엔 'target mode not available' 이 잠깐 나올 수 있음
    time.sleep(5)
    out = ros2("service", "call", "/api/operation_mode/change_to_autonomous", "autoware_adapi_v1_msgs/srv/ChangeOperationMode")
    if "success=True" in out: break
print("engage:", "OK" if "success=True" in out else out.strip()[-200:], flush=True)
# 주행 기록
import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from autoware_adapi_v1_msgs.msg import RouteState
from autoware_internal_planning_msgs.msg import Scenario
rclpy.init(); n = Node("psim_parking_log"); S = dict(x=None, y=None, yaw=0, v=0, route=0, scen="")
def odo(msg):
    p = msg.pose.pose; S.update(x=p.position.x, y=p.position.y, v=msg.twist.twist.linear.x, yaw=2 * math.atan2(p.orientation.z, p.orientation.w))
n.create_subscription(Odometry, "/localization/kinematic_state", odo, 1)
n.create_subscription(RouteState, "/api/routing/state", lambda m_: S.update(route=m_.state), rclpy.qos.QoSProfile(depth=1, durability=rclpy.qos.DurabilityPolicy.TRANSIENT_LOCAL))
n.create_subscription(Scenario, "/planning/scenario_planning/scenario", lambda m_: S.update(scen=m_.current_scenario), 1)
from std_msgs.msg import String as _Str
S["prog"] = ""
def _prog(m_):
    if m_.data != S["prog"]: print(f"  [layers] {m_.data}", flush=True)
    S["prog"] = m_.data
if a.layers: n.create_subscription(_Str, "/sv/route_progress", _prog, rclpy.qos.QoSProfile(depth=1, durability=rclpy.qos.DurabilityPolicy.TRANSIENT_LOCAL))
W = csv.writer(open(a.log, "w")) if a.log else None
W and W.writerow(["t", "x", "y", "yaw", "v", "scenario", "route_state", "goal_dist", "goal_dyaw_deg"])
t0 = time.time(); last = 0; still = 0; prev_scen = None
while time.time() - t0 < a.sec:
    rclpy.spin_once(n, timeout_sec=0.1)
    if S["x"] is None or time.time() - last < 1.0: continue
    last = time.time(); d = math.hypot(S["x"] - gx, S["y"] - gy); dy = math.degrees((S["yaw"] - gyaw + math.pi) % (2 * math.pi) - math.pi)
    W and W.writerow([round(last - t0, 1), round(S["x"], 2), round(S["y"], 2), round(S["yaw"], 3), round(S["v"], 2), S["scen"], S["route"], round(d, 2), round(dy, 1)])
    if S["scen"] != prev_scen: print(f"[{last - t0:5.0f}s] scenario {S['scen']}  goal {d:.1f} m", flush=True); prev_scen = S["scen"]
    if int(last - t0) % 15 == 0: print(f"[{last - t0:5.0f}s] pos ({S['x']:.1f},{S['y']:.1f}) v {S['v']:.2f}  goal {d:.1f} m  dyaw {dy:.0f}°  route_state {S['route']}", flush=True)
    if S["route"] == RouteState.ARRIVED and (not a.layers or S["prog"].startswith("done")): print(f"ARRIVED {last - t0:.0f}s  goal err {d:.2f} m, yaw err {dy:.1f}°", flush=True); break
    still = still + 1 if abs(S["v"]) < 0.05 and not (a.layers and S["route"] == RouteState.ARRIVED) else 0
    if still > a.stuck: print(f"STUCK {a.stuck} s  pos ({S['x']:.1f},{S['y']:.1f}) goal {d:.1f} m scenario {S['scen']}", flush=True); break
else: print("TIMEOUT", flush=True)
