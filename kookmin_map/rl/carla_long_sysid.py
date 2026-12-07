"""CARLA ego 종방향 응답: 브레이크 b / 스로틀 t 를 1 s 유지할 때 평균 가속도 [m/s²] (평지 spawn point 0 근처).  python3 rl/carla_long_sysid.py"""
import math, time, json, numpy as np, carla
WB, DT = 2.84, 0.1
cl = carla.Client("localhost", 2100); cl.set_timeout(60); world = cl.get_world(); orig = world.get_settings()
s_ = world.get_settings(); s_.synchronous_mode = True; s_.fixed_delta_seconds = DT; world.apply_settings(s_)
ego = None; out = []
try:
    base = world.get_map().get_spawn_points()[0]
    ego = world.spawn_actor(world.get_blueprint_library().find("vehicle.lincoln.mkz_2020"), carla.Transform(carla.Location(base.location.x, base.location.y, base.location.z + 300)))
    world.tick()
    for v0 in (4.0, 8.0, 12.0):
        for th, br in [(0, 0), (0, 0.1), (0, 0.2), (0, 0.3), (0, 0.5), (0, 1.0), (0.2, 0), (0.4, 0), (0.6, 0), (1.0, 0)]:
            tf = carla.Transform(carla.Location(base.location.x, base.location.y, base.location.z + 0.3), base.rotation); ego.set_transform(tf); f = tf.get_forward_vector(); vs = []
            for k in range(12):
                if k < 2: ego.set_target_velocity(carla.Vector3D(f.x * v0, f.y * v0, 0))
                ego.apply_control(carla.VehicleControl(throttle=th if k >= 2 else 0.0, brake=br if k >= 2 else 0.0, manual_gear_shift=False)); world.tick()
                vel = ego.get_velocity(); vs.append(math.hypot(vel.x, vel.y))
            acc = (vs[-1] - vs[2]) / (DT * (len(vs) - 3)); out.append(dict(v0=v0, th=th, br=br, acc=round(acc, 2), v_end=round(vs[-1], 2))); print(out[-1], flush=True)
    json.dump(out, open("/workspace/sv/rl/carla_long_sysid.json", "w"), indent=1)
finally:
    world.apply_settings(orig); time.sleep(0.5)
    if ego is not None: ego.destroy()
