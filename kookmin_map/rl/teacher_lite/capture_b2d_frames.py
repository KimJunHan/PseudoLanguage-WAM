# 교사 경량화 측정용 입력 영상 수집: CARLA(B2D 6 캠 배치, 1600x900) 에서 장면 N 개 × (0.5 s 전, 현재) 6 장씩 JPEG 저장.
#   (sv 컨테이너, hipad venv) python3 rl/teacher_lite/capture_b2d_frames.py --port 2200 --town Town05 --n 8 --out rl/teacher_lite/frames
# 정리는 actor destroy 대신 load_world 로 한다(동기 모드에서 센서 destroy 가 서버를 죽인 적 있음).
import argparse
import json
import os
import queue
import sys

import numpy as np

sys.path.insert(0, "/workspace/sv")
import calib  # noqa: E402
import carla  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=2200)
ap.add_argument("--town", default="Town05")
ap.add_argument("--n", type=int, default=8)
ap.add_argument("--npc", type=int, default=40)
ap.add_argument("--out", required=True)
a = ap.parse_args()

cl = carla.Client("localhost", a.port)
cl.set_timeout(120)
w = cl.load_world(a.town)
st = w.get_settings()
st.synchronous_mode, st.fixed_delta_seconds, st.no_rendering_mode = True, 0.05, False
w.apply_settings(st)
tm = cl.get_trafficmanager(8000 + a.port % 1000)
tm.set_synchronous_mode(True)
bl = w.get_blueprint_library()
sp = w.get_map().get_spawn_points()
rng = np.random.default_rng(0)
rng.shuffle(sp)
ego = w.spawn_actor(bl.find("vehicle.lincoln.mkz_2020"), sp[0])
ego.set_autopilot(True, tm.get_port())
for t in sp[1:1 + a.npc]:
    bp = rng.choice(bl.filter("vehicle.*"))
    v = w.try_spawn_actor(bp, t)
    if v:
        v.set_autopilot(True, tm.get_port())
qs, cams = {}, []
for name in calib.CAMERA:
    c = calib.DEFAULT_CAMS[name]
    bp = bl.find("sensor.camera.rgb")
    bp.set_attribute("image_size_x", str(calib.IMG_W))
    bp.set_attribute("image_size_y", str(calib.IMG_H))
    bp.set_attribute("fov", str(c["fov"]))
    tf = carla.Transform(carla.Location(c["x"], c["y"], c["z"]), carla.Rotation(pitch=c["pitch"], yaw=c["yaw"]))
    s = w.spawn_actor(bp, tf, attach_to=ego)
    q = queue.Queue()
    s.listen(q.put)
    qs[name] = q
    cams.append(s)


def grab(frame):
    out = {}
    for n, q in qs.items():
        while True:
            im = q.get(timeout=30)
            if im.frame == frame:
                break
        out[n] = np.frombuffer(im.raw_data, np.uint8).reshape(im.height, im.width, 4)[:, :, :3]   # BGR
    return out


import cv2  # noqa: E402

meta = []
fr = None
for _ in range(100):                     # 출발·가속
    fr = w.tick()
for _ in qs.values():
    pass
for q in qs.values():
    while not q.empty():
        q.get()
k = 0
while k < a.n:
    for _ in range(40):                  # 장면 간격 2 s
        fr = w.tick()
    prev = grab(fr)
    for _ in range(9):
        w.tick()
    fr = w.tick()                        # 0.5 s 뒤 = 현재
    cur = grab(fr)
    v = ego.get_velocity()
    d = os.path.join(a.out, f"{k:03d}")
    os.makedirs(d, exist_ok=True)
    for n in calib.CAMERA:
        cv2.imwrite(os.path.join(d, f"prev_{n}.jpg"), prev[n], [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(os.path.join(d, f"cur_{n}.jpg"), cur[n], [cv2.IMWRITE_JPEG_QUALITY, 95])
    meta.append(dict(k=k, speed=float(np.hypot(v.x, v.y)), town=a.town))
    print(k, meta[-1], flush=True)
    k += 1
    for q in qs.values():
        while not q.empty():
            q.get()
json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=1)
for s in cams:
    s.stop()
st.synchronous_mode = False
w.apply_settings(st)
tm.set_synchronous_mode(False)
cl.load_world(a.town)                    # 정리
print("done")
