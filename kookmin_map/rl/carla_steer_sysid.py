"""CARLA ego(링컨 MKZ) 조향 명령 → 실제 앞바퀴 등가각 측정: 일정 조향으로 0.8 s 달려 요레이트 r 로 δ_eff = atan(L r / v).
2D 환경(운동학 자전거, L = 2.84)과 CARLA 조향 응답 차이를 보정하는 표를 만든다.  python3 rl/carla_steer_sysid.py --port 2100"""
import argparse, math, time, json, numpy as np, carla
ap = argparse.ArgumentParser(); ap.add_argument("--host", default="localhost"); ap.add_argument("--port", type=int, default=2100); a = ap.parse_args()
WB, DT = 2.84, 0.1
cl = carla.Client(a.host, a.port); cl.set_timeout(60); world = cl.get_world(); orig = world.get_settings()
s_ = world.get_settings(); s_.synchronous_mode = True; s_.fixed_delta_seconds = DT; world.apply_settings(s_)
ego = None; out = []
try:
    sp = world.get_map().get_spawn_points(); base = sp[0]
    ego = world.spawn_actor(world.get_blueprint_library().find("vehicle.lincoln.mkz_2020"), carla.Transform(carla.Location(base.location.x, base.location.y, base.location.z + 300)))
    world.tick(); MAXST = max(w.max_steer_angle for w in ego.get_physics_control().wheels)
    for v0 in (4.0, 8.0, 12.0):
        for st in (0.02, 0.05, 0.1, 0.2, 0.35):
            tf = carla.Transform(carla.Location(base.location.x, base.location.y, base.location.z + 0.3), base.rotation); ego.set_transform(tf)
            f = tf.get_forward_vector(); yaws = []; vs = []
            for k in range(10):
                if k < 2: ego.set_target_velocity(carla.Vector3D(f.x * v0, f.y * v0, 0)); ego.set_target_angular_velocity(carla.Vector3D(0, 0, 0))
                ego.apply_control(carla.VehicleControl(throttle=0.0, brake=0.0, steer=st)); world.tick()
                T = ego.get_transform(); vel = ego.get_velocity(); yaws.append(math.radians(T.rotation.yaw)); vs.append(math.hypot(vel.x, vel.y))
            r = np.mean(np.diff(np.unwrap(yaws[5:]))) / DT; v = float(np.mean(vs[5:]))
            d_eff = math.degrees(math.atan(WB * r / max(v, 0.1))); out.append(dict(v=round(v, 2), steer=st, cmd_deg=st * MAXST, eff_deg=round(d_eff, 2), ratio=round(d_eff / (st * MAXST), 3)))
            print(out[-1], flush=True)
    json.dump(dict(maxst=MAXST, rows=out), open("/workspace/sv/rl/carla_steer_sysid.json", "w"), indent=1)
finally:
    world.apply_settings(orig); time.sleep(0.5)
    if ego is not None: ego.destroy()
