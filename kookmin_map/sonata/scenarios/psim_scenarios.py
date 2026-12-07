"""planning simulator 도로주행 시나리오 시험 (Kookmin_campus_garage, 교내 도로).
차선 lanelet 하나(기본 r4_fwd, 484 m, 3.5 m, 20 km/h)를 따라 출발 → 끝 20 m 앞 목표. 장애물은 dummy perception
(/simulation/dummy_perception_publisher/object_info) 로 넣고, 움직이는 것은 이 스크립트가 10 Hz 로 MODIFY 해서 차선을 따라 옮긴다.
시나리오:
  parked        정차 차량 (차선 오른쪽에 붙어 차선 절반 막음)         → 회피 또는 정지, 충돌 없음
  parked_onc    정차 차량 + 반대 차선 마주 오는 차 (6 m/s)            → 마주 오는 차를 보내고 회피
  lead          앞에 느린 차 (2.5 m/s, 40 m 앞)                         → 따라가기(간격 유지), 충돌 없음
  cutin         옆 차선(반대 차선)에서 앞으로 끼어드는 차               → 감속, 충돌 없음
  ped           보행자 무단횡단 (ego 25 m 앞에서 출발, 1.3 m/s)         → 정지·양보 후 재출발
  ped_group     학생 3명 횡단 (간격 두고)                               → 정지·양보 후 재출발
  construction  공사구간: 콘 테이퍼로 차선 오른쪽 1.6 m × 20 m 막음 + 작업 차량 → 회피 또는 정지
  sinkhole      싱크홀: 차선 전체 3.5 × 2.5 m 함몰 (UNKNOWN, 높이 0.3) → 앞에서 정지, 20 s 뒤 복구(삭제)하면 재출발
판정: 충돌(ego 외곽 ∩ 물체) 없음 + 목표 도착(ARRIVED). 기록: 물체와 최소 거리, 최저 속도, 정지 위치(장애물 앞 거리), 소요 시간.
  python3 sonata/scenarios/psim_scenarios.py --scen ped [--lane r4_fwd] [--sec 400] [--log logs/scen_ped.csv]
  python3 sonata/scenarios/psim_scenarios.py --scen all"""
import argparse, math, subprocess, time, csv, uuid, yaml, json, numpy as np, lanelet2
from lanelet2.io import Origin
from lanelet2.projection import UtmProjector
from shapely.geometry import Polygon, Point
ap = argparse.ArgumentParser()
ap.add_argument("--map", default="/root/autoware_data/maps/Kookmin_campus_garage/")
ap.add_argument("--scen", default="all"); ap.add_argument("--lane", default="r4_fwd"); ap.add_argument("--opp", default="r4_bwd")
ap.add_argument("--start_s", type=float, default=15.0); ap.add_argument("--goal_back", type=float, default=20.0)
ap.add_argument("--sec", type=float, default=420); ap.add_argument("--stuck", type=float, default=90)
ap.add_argument("--layers", action="store_true", default=True); ap.add_argument("--log", default="")
ap.add_argument("--summary", default="logs/scenarios.jsonl")
a = ap.parse_args()
o = yaml.safe_load(open(a.map + "map_projector_info.yaml"))["map_origin"]
m, _ = lanelet2.io.loadRobust(a.map + "lanelet2_map.osm", UtmProjector(Origin(o["latitude"], o["longitude"])))
LL = {l.attributes["name"]: l for l in m.laneletLayer if "name" in l.attributes}
class Lane:
    def __init__(s, name):
        c = LL[name].centerline; s.P = np.array([[p.x, p.y, p.z] for p in c]); d = np.linalg.norm(np.diff(s.P[:, :2], axis=0), axis=1)
        s.s = np.r_[0, np.cumsum(d)]; s.L = float(s.s[-1])
    def pose(s, q, lat=0.0):
        q = float(np.clip(q, 0, s.L - 1e-3)); i = int(np.clip(np.searchsorted(s.s, q), 1, len(s.P) - 1)); u = (q - s.s[i - 1]) / max(s.s[i] - s.s[i - 1], 1e-6)
        p = s.P[i - 1] + u * (s.P[i] - s.P[i - 1]); h = math.atan2(*(s.P[i, :2] - s.P[i - 1, :2])[::-1])
        return p[0] - lat * math.sin(h), p[1] + lat * math.cos(h), p[2], h            # lat + = 왼쪽
    def proj(s, x, y):
        d = np.hypot(s.P[:, 0] - x, s.P[:, 1] - y); i = int(np.argmin(d)); return float(s.s[i]), float(d[i])
lane, opp = Lane(a.lane), Lane(a.opp)
def ros2(*args, timeout=30):
    r = subprocess.run(["timeout", str(timeout), "ros2", *args], capture_output=True, text=True); return r.stdout + r.stderr
qs = lambda y: "{x: 0.0, y: 0.0, z: %.6f, w: %.6f}" % (math.sin(y / 2), math.cos(y / 2))
import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from autoware_adapi_v1_msgs.msg import RouteState
from tier4_simulation_msgs.msg import DummyObject
from autoware_perception_msgs.msg import ObjectClassification as OC, Shape
from geometry_msgs.msg import Quaternion, Point32
from std_msgs.msg import String
rclpy.init(); node = Node("psim_scenarios")
pub = node.create_publisher(DummyObject, "/simulation/dummy_perception_publisher/object_info", 10)
S = dict(x=None, y=None, yaw=0.0, v=0.0, route=0, prog="")
def odo(msg):
    p = msg.pose.pose; S.update(x=p.position.x, y=p.position.y, v=msg.twist.twist.linear.x, yaw=2 * math.atan2(p.orientation.z, p.orientation.w))
node.create_subscription(Odometry, "/localization/kinematic_state", odo, 1)
tl = rclpy.qos.QoSProfile(depth=1, durability=rclpy.qos.DurabilityPolicy.TRANSIENT_LOCAL)
node.create_subscription(RouteState, "/api/routing/state", lambda m_: S.update(route=m_.state), tl)
node.create_subscription(String, "/sv/route_progress", lambda m_: S.update(prog=m_.data), tl)
def spin(t):
    e = time.time() + t
    while time.time() < e: rclpy.spin_once(node, timeout_sec=0.05)
# ---------- 물체 ----------
class Obj:
    def __init__(s, kind, dims, label, lane_=None, q=0.0, lat=0.0, v=0.0, heading_off=0.0, xy=None, yaw=None, z_off=None):
        s.id = uuid.uuid4().bytes; s.kind, s.dims, s.label = kind, dims, label; s.lane, s.q, s.lat, s.v, s.hoff = lane_, q, lat, v, heading_off
        s.xy, s.yaw_ = xy, yaw; s.alive = False; s.z_off = dims[2] / 2 if z_off is None else z_off
    def pose(s):
        if s.xy is not None: x, y = s.xy; z = lane.pose(lane.proj(x, y)[0])[2]; return x, y, z, s.yaw_
        x, y, z, h = s.lane.pose(s.q, s.lat); return x, y, z, h + s.hoff
    def poly(s):
        x, y, _, h = s.pose(); L, W_ = s.dims[0] / 2, s.dims[1] / 2; c, d = math.cos(h), math.sin(h)
        return Polygon([(x + c * u - d * w, y + d * u + c * w) for u, w in ((L, W_), (L, -W_), (-L, -W_), (-L, W_))])
    def msg(s, action):
        m_ = DummyObject(); m_.header.frame_id = "map"; m_.header.stamp = node.get_clock().now().to_msg(); m_.id.uuid = list(s.id)
        x, y, z, h = s.pose(); P = m_.initial_state.pose_covariance.pose; P.position.x, P.position.y, P.position.z = x, y, z + s.z_off
        P.orientation = Quaternion(x=0.0, y=0.0, z=math.sin(h / 2), w=math.cos(h / 2))
        m_.initial_state.twist_covariance.twist.linear.x = float(s.v if s.lane is not None and s.hoff == 0 else (abs(s.v)))
        m_.classification.label = s.label; m_.classification.probability = 1.0
        m_.shape.type = Shape.BOUNDING_BOX; m_.shape.dimensions.x, m_.shape.dimensions.y, m_.shape.dimensions.z = s.dims
        m_.max_velocity = float(max(abs(s.v), 0.0)); m_.min_velocity = float(-max(abs(s.v), 0.0)); m_.action = action; return m_
    def add(s): pub.publish(s.msg(DummyObject.ADD)); s.alive = True
    def mod(s): pub.publish(s.msg(DummyObject.MODIFY))
    def delete(s): pub.publish(s.msg(DummyObject.DELETE)); s.alive = False
def delete_all():
    m_ = DummyObject(); m_.header.frame_id = "map"; m_.action = DummyObject.DELETEALL
    for _ in range(3): pub.publish(m_); spin(0.2)
CAR, PED, UNK = (4.6, 1.9, 1.6), (0.5, 0.5, 1.7), None
def ped_cross(q, side_lat, v=1.3, delay=0.0):
    """오른쪽(lat<0) 길가에서 왼쪽으로 건너는 보행자: 차선 좌표에서 heading +90°"""
    o_ = Obj("ped", PED, OC.PEDESTRIAN, lane, q, side_lat, v=v, heading_off=math.pi / 2); o_.cross_v = v; o_.delay = delay; return o_
def build(sc, s0):
    """시나리오별 물체와 동작 정의. 반환: (물체 목록, 업데이트 함수, 막힘 판정 기준 물체 s)"""
    O = []; info = {}
    if sc in ("parked", "parked_onc"):
        O.append(Obj("parked", CAR, OC.CAR, lane, s0 + 110, -0.9)); info["block_s"] = s0 + 110
        if sc == "parked_onc":
            onc = Obj("oncoming", CAR, OC.CAR, opp, opp.L - (s0 + 160), 0.0, v=6.0); onc.move = True; O.append(onc)
    elif sc == "lead":
        ld = Obj("lead", CAR, OC.CAR, lane, s0 + 40, 0.0, v=2.5); ld.move = True; O.append(ld)
    elif sc == "cutin":
        ci = Obj("cutin", CAR, OC.CAR, lane, s0 + 70, 3.5, v=4.0); ci.move = True; ci.cut = (s0 + 85, s0 + 100); O.append(ci)
    elif sc == "ped":
        p = ped_cross(s0 + 150, -2.6); p.trigger = 25.0; O.append(p); info["block_s"] = s0 + 150
    elif sc == "ped_group":
        for k, (dq, dl) in enumerate(((0, -2.6), (1.2, -3.4), (-1.0, -4.2))):
            p = ped_cross(s0 + 150 + dq, dl, v=1.1 + 0.15 * k); p.trigger = 28.0; O.append(p)
        info["block_s"] = s0 + 150
    elif sc == "construction":
        q0 = s0 + 120
        for k in range(9):                                   # 콘 테이퍼: 오른쪽 끝(-1.6)에서 안쪽 -0.15 까지 6 m, 이후 14 m 일정
            u = min(k / 3.0, 1.0); O.append(Obj(f"cone{k}", (0.4, 0.4, 0.7), OC.UNKNOWN, lane, q0 + 2.5 * k, -1.75 + 1.45 * u))
        O.append(Obj("work_truck", (5.5, 2.0, 2.5), OC.TRUCK, lane, q0 + 12, -1.9))
        info["block_s"] = q0
    elif sc == "sinkhole":
        h = Obj("sinkhole", (2.5, 3.5, 0.3), OC.UNKNOWN, lane, s0 + 130, 0.0); h.repair_after = 20.0; O.append(h); info["block_s"] = s0 + 130 - 1.25
    else: raise SystemExit("unknown scenario " + sc)
    return O, info
def ego_poly():
    x, y, h = S["x"], S["y"], S["yaw"]; c, d = math.cos(h), math.sin(h)
    return Polygon([(x + c * u - d * w, y + d * u + c * w) for u, w in ((3.79, 0.96), (3.79, -0.96), (-1.1, -0.96), (-1.1, 0.96))])
def run(sc):
    delete_all()
    s0 = a.start_s; sx, sy, sz, sh = lane.pose(s0); gq = lane.L - a.goal_back; gx, gy, gz, gh = lane.pose(gq)
    cov = "[" + ",".join(["0.25" if i in (0, 7) else ("0.07" if i == 35 else "0") for i in range(36)]) + "]"
    ros2("topic", "pub", "--once", "/initialpose", "geometry_msgs/msg/PoseWithCovarianceStamped",
         "{header: {frame_id: map}, pose: {pose: {position: {x: %.3f, y: %.3f, z: %.3f}, orientation: %s}, covariance: %s}}" % (sx, sy, sz, qs(sh), cov))
    spin(6.0)
    O, info = build(sc, s0)
    for o_ in O:
        if not hasattr(o_, "trigger") and not hasattr(o_, "delay_add"): o_.add()
    spin(2.0)
    ros2("service", "call", "/api/routing/clear_route", "autoware_adapi_v1_msgs/srv/ClearRoute")
    out = ros2("service", "call", "/sv/set_route_points" if a.layers else "/api/routing/set_route_points", "autoware_adapi_v1_msgs/srv/SetRoutePoints",
               "{header: {frame_id: map}, option: {allow_goal_modification: true}, goal: {position: {x: %.3f, y: %.3f, z: %.3f}, orientation: %s}, waypoints: []}" % (gx, gy, gz, qs(gh)))
    if "success=True" not in out: print(sc, "route 실패", out[-300:], flush=True); return dict(scen=sc, result="ROUTE_FAIL")
    for _ in range(8):
        spin(4.0); out = ros2("service", "call", "/api/operation_mode/change_to_autonomous", "autoware_adapi_v1_msgs/srv/ChangeOperationMode")
        if "success=True" in out: break
    print(f"== {sc}: start s={s0:.0f} goal s={gq:.0f} ({lane.L:.0f} m lane), engage {'OK' if 'success=True' in out else 'FAIL'}", flush=True)
    W = csv.writer(open(a.log or f"logs/scen_{sc}.csv", "w")); W.writerow(["t", "x", "y", "v", "ego_s", "min_gap", "objs"])
    t0 = time.time(); last = 0; still_t = None; R = dict(scen=sc, collision=False, min_gap=99.0, min_v_after_start=99.0, stop_before=None, result="TIMEOUT")
    moved = False; repaired_at = None
    while time.time() - t0 < a.sec:
        rclpy.spin_once(node, timeout_sec=0.02)
        now = time.time(); dt = now - last
        if S["x"] is None or dt < 0.1: continue
        last = now; es, _ = lane.proj(S["x"], S["y"]); ep = ego_poly()
        for o_ in O:                                       # 동작
            if hasattr(o_, "trigger") and not o_.alive and getattr(o_, "done", False) is False:
                if o_.q - es <= o_.trigger: o_.add(); o_.t_on = now
                continue
            if not o_.alive: continue
            if o_.kind == "ped":
                if now - o_.t_on > getattr(o_, "delay", 0.0): o_.lat += o_.cross_v * dt
                if o_.lat > 6.0: o_.delete(); o_.done = True
                else: o_.mod()
            elif getattr(o_, "move", False):
                if o_.lane is lane: o_.q += o_.v * dt
                else: o_.q += o_.v * dt
                if getattr(o_, "cut", None):                # 끼어들기: 앞으로 가며 옆 차선(+3.5) → 내 차선(0)
                    c0, c1 = o_.cut; o_.lat = 3.5 * float(np.clip((c1 - o_.q) / (c1 - c0), 0, 1))
                if (o_.lane is lane and o_.q > gq - 35) or (o_.lane is opp and o_.q > opp.L - 5): o_.delete()
                else: o_.mod()
            elif hasattr(o_, "repair_after") and still_t is not None and now - still_t > o_.repair_after:
                o_.delete(); repaired_at = now - t0; print(f"  [{now - t0:5.0f}s] 싱크홀 복구(삭제), ego 정지 위치: 싱크홀 앞 {R['stop_before']:.1f} m", flush=True)
        gaps = [ep.distance(o_.poly()) for o_ in O if o_.alive]
        g = min(gaps) if gaps else 99.0; R["min_gap"] = min(R["min_gap"], g)
        if gaps and g <= 0.0 and not R["collision"]: R["collision"] = True; print(f"  [{now - t0:5.0f}s] 충돌! ego s={es:.1f}", flush=True)
        if abs(S["v"]) > 1.0: moved = True
        if moved: R["min_v_after_start"] = min(R["min_v_after_start"], abs(S["v"]))
        if abs(S["v"]) < 0.05 and moved:
            if still_t is None:
                still_t = now
                if "block_s" in info and es < info["block_s"]: R["stop_before"] = info["block_s"] - (es + 3.79); print(f"  [{now - t0:5.0f}s] 정지 ego s={es:.1f}, 장애물 앞 {R['stop_before']:.1f} m, 최소 간격 {R['min_gap']:.2f} m", flush=True)
        else: still_t = None
        W.writerow([round(now - t0, 1), round(S["x"], 2), round(S["y"], 2), round(S["v"], 2), round(es, 1), round(g, 2), sum(o_.alive for o_ in O)])
        if int(now - t0) % 20 == 0 and dt > 0.09 and abs((now - t0) % 20) < 0.11: print(f"  [{now - t0:5.0f}s] s={es:.0f}/{gq:.0f} v={S['v']:.1f} gap={g:.1f}", flush=True)
        if S["route"] == RouteState.ARRIVED and (S["prog"].startswith("done") or not a.layers) and es > gq - 8:
            R["result"] = "ARRIVED"; R["t"] = round(now - t0); break
        if still_t is not None and now - still_t > a.stuck: R["result"] = "STUCK"; R["stuck_s"] = round(es, 1); break
    R["t"] = R.get("t", round(time.time() - t0)); R["min_gap"] = round(R["min_gap"], 2); R["min_v_after_start"] = round(R["min_v_after_start"], 2)
    if repaired_at: R["repaired_at"] = round(repaired_at)
    R["pass"] = R["result"] == "ARRIVED" and not R["collision"]
    print(f"결과 {sc}: {R['result']} {'PASS' if R['pass'] else 'FAIL'}  t={R['t']}s 충돌={R['collision']} 최소간격={R['min_gap']} m 정지위치(장애물 앞)={R['stop_before']}", flush=True)
    delete_all(); open(a.summary, "a").write(json.dumps(R, ensure_ascii=False) + "\n")
    return R
ALL = ["parked", "parked_onc", "lead", "cutin", "ped", "ped_group", "construction", "sinkhole"]
for sc in (ALL if a.scen == "all" else a.scen.split(",")):
    run(sc); spin(5.0)
