#!/usr/bin/env python3
"""CARLA spectator 카메라가 ego 차량을 뒤에서 따라가게 한다 (창 모드 CARLA 서버에서 주행 관찰용).
  python scripts/spectator_follow.py [--port 2100] [--dist 9] [--height 4]
동기 모드에서 wait_for_tick 만 쓰고 액터는 만들지도 지우지도 않는다."""
import argparse, math, time, carla
ap = argparse.ArgumentParser(); ap.add_argument("--host", default="localhost"); ap.add_argument("--port", type=int, default=2100)
ap.add_argument("--dist", type=float, default=9.0); ap.add_argument("--height", type=float, default=4.0); ap.add_argument("--pitch", type=float, default=-15.0)
a = ap.parse_args()
c = carla.Client(a.host, a.port); c.set_timeout(10.0); w = c.get_world(); spec = w.get_spectator(); ego = None
while True:
    try:
        w.wait_for_tick()
        if ego is None:
            vs = [v for v in w.get_actors().filter("vehicle.*") if v.attributes.get("role_name") in ("ego_vehicle", "hero")] or list(w.get_actors().filter("vehicle.*"))
            if not vs: time.sleep(1.0); continue
            ego = vs[0]; print("following", ego.type_id, ego.id, flush=True)
        t = ego.get_transform(); yaw = math.radians(t.rotation.yaw)
        loc = carla.Location(t.location.x - a.dist * math.cos(yaw), t.location.y - a.dist * math.sin(yaw), t.location.z + a.height)
        spec.set_transform(carla.Transform(loc, carla.Rotation(pitch=a.pitch, yaw=t.rotation.yaw)))
    except RuntimeError as e:   # 서버 재시작·월드 교체 시 재연결
        print("retry:", e, flush=True); ego = None; time.sleep(2.0)
        try: w = c.get_world(); spec = w.get_spectator()
        except RuntimeError: pass
