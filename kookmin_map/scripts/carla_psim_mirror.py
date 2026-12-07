#!/usr/bin/env python3
"""psim(planning_simulator) 상태를 CARLA 에 비춘다 (보기용, 물리 없음).
  - --load: CARLA 에 국민대 OpenDRIVE 월드 + 건물·주차장 블록 생성 (scripts/patch_carla_interface.py 의 LOAD_WORLD_SV 재사용)
  - ego: /localization/kinematic_state → role_name=ego_vehicle 차량을 순간이동 (view_director.py 가 spectator 로 따라감)
  - 물체: /perception/object_recognition/objects (dummy perception: 시나리오 장애물) → 차량·보행자·콘, 크고 낮은 UNKNOWN(싱크홀)은 빨간 상자 표시
좌표: CARLA (x, -y), yaw 부호 반대. 평지 월드는 z = 바닥 + 작은 여유, --real_z(Kookmin_carla_3d) 면 psim z 그대로.
  python scripts/carla_psim_mirror.py [--load MAP_DIR] [--port 2100]"""
import argparse, math, os, re, time, threading
import carla, rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from autoware_perception_msgs.msg import PredictedObjects, ObjectClassification as OC
ap = argparse.ArgumentParser(); ap.add_argument("--host", default="localhost"); ap.add_argument("--port", type=int, default=2100)
ap.add_argument("--load", default=""); ap.add_argument("--real_z", action="store_true", help="높이 있는 월드(Kookmin_carla_3d): psim z 그대로"); ap.add_argument("--ego_bp", default="vehicle.lincoln.mkz_2020"); a = ap.parse_args()
client = carla.Client(a.host, a.port); client.set_timeout(300.0 if a.load else 60.0)
if a.load:
    src = open(os.path.join(os.path.dirname(__file__), "patch_carla_interface.py")).read()
    code = re.search(r"LOAD_WORLD_SV = '''(.*?)'''", src, re.S).group(1)
    g = dict(carla=carla, os=os); exec(code, g)
    os.environ.setdefault("AW_WALL_H", "0.0")                  # 층마다 겹친 주차장 도로에 연석이 생기지 않게
    os.environ["AW_CARLA_XODR"] = os.path.join(a.load, "carla_map.xodr")
    pj = os.path.join(a.load, "carla_props.json")
    if os.path.exists(pj): os.environ["AW_CARLA_PROPS"] = pj
    t0 = time.time(); g["_sv_load_world"](client, ""); print(f"world loaded {time.time() - t0:.0f}s", flush=True)
world = client.get_world(); s = world.get_settings()
if s.synchronous_mode: s.synchronous_mode = False; world.apply_settings(s)
world.set_weather(carla.WeatherParameters.ClearNoon)
bl = world.get_blueprint_library()
def bp(name, role=None):
    b = bl.find(name)
    if role: b.set_attribute("role_name", role)
    return b
for v in world.get_actors().filter("vehicle.*"):              # 이전 실행에서 남은 ego·물체 (비동기 모드라 지워도 안전)
    if v.attributes.get("role_name", "").startswith(("ego_vehicle", "mirror_")): v.destroy()
for v in world.get_actors().filter("walker.*"):
    if v.attributes.get("role_name", "").startswith("mirror_"): v.destroy()
TF = lambda x, y, z, yaw: carla.Transform(carla.Location(x=x, y=-y, z=z), carla.Rotation(yaw=-math.degrees(yaw)))
class Mirror(Node):
    def __init__(s):
        super().__init__("carla_psim_mirror"); s.ego = None; s.objs = {}; s.lock = threading.Lock(); s.pose = None; s.obj_msg = None
        s.create_subscription(Odometry, "/localization/kinematic_state", lambda m: setattr(s, "pose", m.pose.pose), 1)
        s.create_subscription(PredictedObjects, "/perception/object_recognition/objects", lambda m: setattr(s, "obj_msg", m), 1)
    def ground(s, x, y):
        return 0.0
    def step(s):
        if s.pose is not None:
            p = s.pose; yaw = 2 * math.atan2(p.orientation.z, p.orientation.w)
            # base_link(뒷차축) → 차체 중심 1.4 m 앞
            cx, cy = p.position.x + 1.4 * math.cos(yaw), p.position.y + 1.4 * math.sin(yaw)
            t = TF(cx, cy, (p.position.z + 0.05) if a.real_z else 0.05, yaw)
            if s.ego is None:
                s.ego = world.try_spawn_actor(bp(a.ego_bp, "ego_vehicle"), t)
                if s.ego: s.ego.set_simulate_physics(False); print("ego spawned", flush=True)
            else: s.ego.set_transform(t)
        m = s.obj_msg
        if m is None: return
        seen = set()
        for o in m.objects:
            k = bytes(o.object_id.uuid).hex(); seen.add(k); P = o.kinematics.initial_pose_with_covariance.pose
            yaw = 2 * math.atan2(P.orientation.z, P.orientation.w); lab = o.classification[0].label if o.classification else 0
            d = o.shape.dimensions; z0 = (P.position.z - d.z / 2 + 0.05) if a.real_z else 0.05; t = TF(P.position.x, P.position.y, z0, yaw)
            if lab == OC.UNKNOWN and d.x * d.y > 2.0:            # 싱크홀 등: 빨간 상자(0.15 s 마다 다시 그림)
                world.debug.draw_box(carla.BoundingBox(t.location, carla.Vector3D(d.x / 2, d.y / 2, 0.05)), t.rotation, 0.1, carla.Color(200, 0, 0), 0.3)
                continue
            if k not in s.objs:
                name = {OC.CAR: "vehicle.tesla.model3", OC.TRUCK: "vehicle.carlamotors.carlacola", OC.BUS: "vehicle.mitsubishi.fusorosa",
                        OC.PEDESTRIAN: "walker.pedestrian.0012", OC.BICYCLE: "vehicle.diamondback.century", OC.MOTORCYCLE: "vehicle.yamaha.yzf"}.get(lab, "static.prop.constructioncone")
                b = bl.find(name)
                if b.has_attribute("role_name"): b.set_attribute("role_name", "mirror_" + k[:6])
                if name.startswith("walker"): t.location.z = z0 + 0.95
                act = world.try_spawn_actor(b, t)
                if act is None: continue
                try: act.set_simulate_physics(False)
                except Exception: pass
                s.objs[k] = act
            else:
                if lab == OC.PEDESTRIAN: t.location.z = z0 + 0.95
                s.objs[k].set_transform(t)
        for k in [k for k in s.objs if k not in seen]: s.objs.pop(k).destroy()
rclpy.init(); n = Mirror(); print("mirror running", flush=True)
while rclpy.ok():
    rclpy.spin_once(n, timeout_sec=0.05)
    try: n.step()
    except RuntimeError as e: print("carla:", e, flush=True); time.sleep(1.0)
    time.sleep(0.05)
