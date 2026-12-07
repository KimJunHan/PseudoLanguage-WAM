"""S7 주행 기록(logs/drive13.csv: HiP-AD 지도 + Autoware 로 국민대 CARLA 월드를 달린 궤적)을 CARLA 에서 자세 재생해 추적 카메라 프레임 저장.
차량 물리는 끄고 기록된 (x, y, yaw) 를 시간 보간해 놓는다 (높이·피치는 지도 노면). 발표 영상용 (sv 컨테이너, CARLA 2100).
  python3 report/videos/carla_drive_replay.py --csv logs/drive13.csv --speed 8 --out logs/carla_video/drive13
"""
import argparse, csv, json, math, os, time
import numpy as np, cv2, carla

ap = argparse.ArgumentParser()
ap.add_argument("--csv", default="logs/drive13.csv"); ap.add_argument("--speed", type=float, default=8.0); ap.add_argument("--fps", type=int, default=20)
ap.add_argument("--out", default="logs/carla_video/drive13"); ap.add_argument("--port", type=int, default=2100)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
R = list(csv.DictReader(open(a.csv)))
T = np.array([float(r["t"]) for r in R]); X = np.array([float(r["x"]) for r in R]); Y = np.array([float(r["y"]) for r in R])
YAW = np.unwrap(np.radians([float(r["yaw"]) for r in R])); V = np.array([float(r["speed"]) for r in R])
LD = np.array([float(r["lane_dev"]) if r["lane_dev"] != "nan" else np.nan for r in R])

cl = carla.Client("localhost", a.port); cl.set_timeout(60); world = cl.get_world(); cmap = world.get_map(); bl = world.get_blueprint_library()
# 좌표 규약 확인: CARLA (x, y) 인지 ROS (x, −y) 인지 → 도로 중심까지 거리가 작은 쪽
def mdist(sg):
    d = []
    for i in range(0, len(X), max(1, len(X) // 40)):
        q = carla.Location(float(X[i]), float(sg * Y[i]), 0.0); w = cmap.get_waypoint(q, project_to_road=True)
        d.append(math.hypot(w.transform.location.x - q.x, w.transform.location.y - q.y))
    return float(np.median(d))
SG = 1.0 if mdist(1.0) <= mdist(-1.0) else -1.0
print("y sign", SG, "median lane dist", round(min(mdist(1.0), mdist(-1.0)), 2), flush=True)

orig = world.get_settings(); s = world.get_settings(); s.synchronous_mode = True; s.fixed_delta_seconds = 0.05; world.apply_settings(s)
ego = cam = None; Q = []
try:
    sp = cmap.get_spawn_points()[0].location
    ego = world.spawn_actor(bl.find("vehicle.lincoln.mkz_2020"), carla.Transform(carla.Location(sp.x, sp.y, sp.z + 300)))
    ego.set_simulate_physics(False)
    cb = bl.find("sensor.camera.rgb"); cb.set_attribute("image_size_x", "1280"); cb.set_attribute("image_size_y", "720"); cb.set_attribute("fov", "80")
    cam = world.spawn_actor(cb, carla.Transform(carla.Location(x=-8.5, z=4.2), carla.Rotation(pitch=-17)), attach_to=ego); cam.listen(Q.append)
    world.tick(); meta = []
    n = int((T[-1] - T[0]) * a.fps / a.speed)
    for k in range(n):
        t = T[0] + k * a.speed / a.fps
        x, y, yaw = np.interp(t, T, X), SG * np.interp(t, T, Y), SG * np.interp(t, T, YAW)
        w = cmap.get_waypoint(carla.Location(float(x), float(y), 0.0), project_to_road=True)
        ego.set_transform(carla.Transform(carla.Location(float(x), float(y), w.transform.location.z + 0.05), carla.Rotation(pitch=w.transform.rotation.pitch, yaw=math.degrees(yaw))))
        fr = world.tick(); img = None; t_w = time.time()
        while img is None and time.time() - t_w < 3.0:          # 렌더 프레임이 늦게 도착 → 같은 frame 까지 대기
            if not Q: time.sleep(0.005); continue
            im = Q.pop(0)
            if im.frame == fr: img = im
        if img is None: continue
        arr = np.frombuffer(img.raw_data, np.uint8).reshape(img.height, img.width, 4)[:, :, :3]
        cv2.imwrite(os.path.join(a.out, f"{k:05d}.jpg"), arr, [cv2.IMWRITE_JPEG_QUALITY, 92])
        meta.append(dict(i=k, t=round(t - T[0], 1), x=round(float(x), 2), y=round(float(y), 2), v=round(float(np.interp(t, T, V)), 2), ld=round(float(np.interp(t, T, np.nan_to_num(LD))), 2)))
    json.dump(dict(csv=a.csv, speed=a.speed, fps=a.fps, sign=SG, traj=[[round(float(p), 1) for p in X[::5]], [round(float(SG * p), 1) for p in Y[::5]]], frames=meta), open(os.path.join(a.out, "meta.json"), "w"))
    print("frames", len(meta), flush=True)
finally:
    world.apply_settings(orig); time.sleep(0.5)          # 비동기로 돌린 뒤 정리
    if cam is not None: cam.stop()
    for x in (cam, ego):
        try: x is not None and x.destroy()
        except Exception: pass
