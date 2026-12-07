#!/usr/bin/env python3
"""Autoware×CARLA 주행 기록: 0.5 s 마다 ego(CARLA 진짓값)·차로중심 편차·궤적 편차·조향을 CSV 로 남기고,
정체(속도 <0.05 m/s 가 --stall s 이상이며 제어 속도 명령 >0.1) 또는 도착(routing state 3) 시 종료.
    python scripts/drive_log.py --out logs/drive.csv [--port 2100] [--stall 25] [--max 900]
"""
import argparse, csv, math, time
import numpy as np, carla, rclpy
from rclpy.node import Node
from autoware_planning_msgs.msg import Trajectory
from autoware_control_msgs.msg import Control
from autoware_adapi_v1_msgs.msg import RouteState
from nav_msgs.msg import Odometry
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy

ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--port", type=int, default=2100)
ap.add_argument("--stall", type=float, default=25.0); ap.add_argument("--max", type=float, default=900.0); a = ap.parse_args()
rclpy.init(); n = Node("drive_log"); st = {}
n.create_subscription(Trajectory, "/planning/scenario_planning/trajectory", lambda m: st.__setitem__("traj", m), 1)
n.create_subscription(Control, "/control/command/control_cmd", lambda m: st.__setitem__("cmd", m), 1)
n.create_subscription(Odometry, "/localization/kinematic_state", lambda m: st.__setitem__("kin", m), 1)
n.create_subscription(RouteState, "/api/routing/state", lambda m: st.__setitem__("route", m.state),
                      QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL))
c = carla.Client("localhost", a.port); c.set_timeout(10.0); w = c.get_world(); w.wait_for_tick(); cm = w.get_map()
ego = [v for v in w.get_actors().filter("vehicle.*")][0]
f = open(a.out, "w"); wr = csv.writer(f)
wr.writerow(["t", "x", "y", "yaw", "speed", "lane_dev", "lane_dyaw", "traj_dev", "traj_v", "cmd_v", "cmd_steer", "carla_steer", "throttle", "brake", "junction", "ekf_lat", "ekf_lon", "ekf_dyaw"])
t0 = time.time(); stall_since = None; last = ""
while time.time() - t0 < a.max:
    for _ in range(5): rclpy.spin_once(n, timeout_sec=0.1)
    tf = ego.get_transform(); e = tf.location; yaw = -math.radians(tf.rotation.yaw); v = ego.get_velocity(); sp = math.hypot(v.x, v.y)
    wp = cm.get_waypoint(e, project_to_road=True, lane_type=carla.LaneType.Driving)
    ld = ldy = float("nan"); junc = ""
    if wp:
        l = wp.transform.location; wy = -math.radians(wp.transform.rotation.yaw)
        # 부호: 차로 진행방향 기준 왼쪽 +
        ld = -math.sin(wy) * (e.x - l.x) + math.cos(wy) * (-e.y - (-l.y)); ldy = math.degrees((yaw - wy + math.pi) % (2 * math.pi) - math.pi); junc = wp.is_junction
    td = tv = float("nan")
    if "traj" in st and len(st["traj"].points) > 1:
        P = np.array([[p.pose.position.x, p.pose.position.y] for p in st["traj"].points]); d = np.hypot(P[:, 0] - e.x, P[:, 1] + e.y)
        i = int(d.argmin()); j = min(i + 1, len(P) - 1); k = max(i - 1, 0); h = math.atan2(P[j][1] - P[k][1], P[j][0] - P[k][0])
        td = -math.sin(h) * (e.x - P[i][0]) + math.cos(h) * (-e.y - P[i][1]); tv = st["traj"].points[i].longitudinal_velocity_mps
    cmd = st.get("cmd"); cv = cmd.longitudinal.velocity if cmd else float("nan"); cs = cmd.lateral.steering_tire_angle if cmd else float("nan")
    ctl = ego.get_control()
    el = eo = ey = float("nan")
    if "kin" in st:   # EKF(Autoware) 자세 − CARLA 진짓값: 차량 진행방향 기준 횡/종 오차, yaw 오차
        kp = st["kin"].pose.pose.position; kq = st["kin"].pose.pose.orientation
        kyaw = math.atan2(2 * (kq.w * kq.z + kq.x * kq.y), 1 - 2 * (kq.y * kq.y + kq.z * kq.z))
        dx, dy = kp.x - e.x, kp.y - (-e.y)
        el = -math.sin(yaw) * dx + math.cos(yaw) * dy; eo = math.cos(yaw) * dx + math.sin(yaw) * dy
        ey = math.degrees((kyaw - yaw + math.pi) % (2 * math.pi) - math.pi)
    wr.writerow([round(time.time() - t0, 1), round(e.x, 2), round(-e.y, 2), round(math.degrees(yaw), 1), round(sp, 2), round(ld, 2), round(ldy, 1), round(td, 2), round(tv, 2), round(cv, 2), round(cs, 3), round(ctl.steer, 3), round(ctl.throttle, 2), round(ctl.brake, 2), junc, round(el, 2), round(eo, 2), round(ey, 1)]); f.flush()
    if st.get("route") == 3: print("ARRIVED", round(time.time() - t0), "s"); break
    if sp < 0.05 and not math.isnan(cv) and cv > 0.1:
        stall_since = stall_since or time.time()
        if time.time() - stall_since > a.stall: print("STALL at (%.1f, %.1f) lane_dev %.2f dyaw %.1f" % (e.x, -e.y, ld, ldy)); break
    else: stall_since = None
    time.sleep(0.5)
f.close()
