#!/usr/bin/env python3
"""CARLA 월드를 위에서 내려다본 사진 (화면 캡처 대신 카메라 센서): 지도 좌표(x, y) 위 h m.
  python scripts/carla_topshot.py X Y H out.png [--port 2100] [--fov 90] [--pitch -30 --heading 45]  (H = CARLA 절대 높이 = 지도 z)
카메라(role_name=sv_topshot)는 한 번 만들고 재사용한다 — 동기 모드에서 destroy 하면 서버가 죽은 적이 있어 지우지 않음."""
import argparse, queue, numpy as np, cv2, carla
ap = argparse.ArgumentParser(); ap.add_argument("x", type=float); ap.add_argument("y", type=float); ap.add_argument("h", type=float); ap.add_argument("out")
ap.add_argument("--port", type=int, default=2100); ap.add_argument("--fov", type=float, default=90)
ap.add_argument("--pitch", type=float, default=-90); ap.add_argument("--heading", type=float, default=90, help="지도 방위(도, 0=동 90=북): 비스듬히 볼 때 바라보는 쪽")
a = ap.parse_args()
c = carla.Client("localhost", a.port); c.set_timeout(20); w = c.get_world(); w.wait_for_tick()
cam = next((s for s in w.get_actors().filter("sensor.camera.rgb") if s.attributes.get("role_name") == "sv_topshot"), None)
tf = carla.Transform(carla.Location(a.x, -a.y, a.h), carla.Rotation(pitch=a.pitch, yaw=-a.heading))
if cam is None:
    bp = w.get_blueprint_library().find("sensor.camera.rgb")
    for k, v in (("image_size_x", "1280"), ("image_size_y", "960"), ("fov", str(a.fov)), ("role_name", "sv_topshot")): bp.set_attribute(k, v)
    cam = w.spawn_actor(bp, tf)
else: cam.set_transform(tf)
q = queue.Queue(); cam.listen(q.put)
for _ in range(3): img = q.get(timeout=30)            # 이동 직후 프레임은 건너뜀
cam.stop()
A = np.frombuffer(img.raw_data, np.uint8).reshape(img.height, img.width, 4)[..., :3]
cv2.imwrite(a.out, A); print("saved", a.out)
