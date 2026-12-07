"""CARLA OpenDRIVE 월드(큐브 건물 포함)를 라이다로 스캔해 Autoware NDT 용 pointcloud_map.pcd 생성.
실측 라이다 지도는 CARLA 큐브 월드와 맞지 않아(나무·연석·경사) NDT 가 튄다. CARLA 자체를 스캔한 지도를 쓴다.
    python scripts/carla_make_pcd.py --xodr MAP/carla_map.xodr --props MAP/carla_props.json --out MAP/pointcloud_map.pcd [--port 2100]
Autoware/interface 를 내린 상태(CARLA 서버만)에서 실행. 월드를 새로 생성하고 건물을 놓은 뒤 모든 차로 waypoint(--step m)에서
라이다(z 2 m) 스캔을 모아 0.2 m voxel 로 저장. 좌표: CARLA (x, y, z) → map (x, -y, z).
"""
import argparse, json, os, queue, time
import numpy as np
import carla

ap = argparse.ArgumentParser()
ap.add_argument("--host", default="localhost"); ap.add_argument("--port", type=int, default=2100)
ap.add_argument("--xodr", required=True); ap.add_argument("--props"); ap.add_argument("--out", required=True)
ap.add_argument("--step", type=float, default=3.0); ap.add_argument("--range", type=float, default=80.0)
a = ap.parse_args()

client = carla.Client(a.host, a.port); client.set_timeout(120.0)
p = carla.OpendriveGenerationParameters(vertex_distance=1.0, max_road_length=50.0, wall_height=float(os.environ.get("AW_WALL_H", "0.3")),
                                        additional_width=0.6, smooth_junctions=True,
                                        enable_mesh_visibility=True, enable_pedestrian_navigation=True)
world = client.generate_opendrive_world(open(a.xodr).read(), p)
ok = 0
if a.props:
    d = json.load(open(a.props))
    bp = world.get_blueprint_library().find("static.prop.mesh"); bp.set_attribute("mesh_path", d["mesh"])
    for s in sorted({round(c[4], 2) for c in d["cubes"]}):
        bp.set_attribute("scale", str(s))
        batch = [carla.command.SpawnActor(bp, carla.Transform(carla.Location(x, y, z), carla.Rotation(yaw=yaw)))
                 for x, y, z, yaw, s_, *_ in d["cubes"] if round(s_, 2) == s]
        ok += sum(not r.error for r in client.apply_batch_sync(batch))
    batch = []
    for mesh, x, y, z, yaw, sc in d.get("props", []):
        bp.set_attribute("mesh_path", mesh); bp.set_attribute("scale", str(sc))
        batch.append(carla.command.SpawnActor(bp, carla.Transform(carla.Location(x, y, z), carla.Rotation(yaw=yaw))))
    if batch: client.apply_batch_sync(batch)
    print(f"cubes {ok}/{len(d['cubes'])}, props {len(batch)}", flush=True)

st = world.get_settings(); st.synchronous_mode = True; st.fixed_delta_seconds = 0.05; world.apply_settings(st)
lb = world.get_blueprint_library().find("sensor.lidar.ray_cast")
for k, v in {"channels": "64", "range": str(a.range), "points_per_second": "1300000", "rotation_frequency": "20",
             "upper_fov": "15", "lower_fov": "-25", "dropoff_general_rate": "0.0", "noise_stddev": "0.0"}.items():
    lb.set_attribute(k, v)
wps = world.get_map().generate_waypoints(a.step)
print(f"waypoints {len(wps)}", flush=True)
q = queue.Queue()
lidar = world.spawn_actor(lb, carla.Transform(wps[0].transform.location + carla.Location(z=2.0)))
lidar.listen(q.put)
chunks = []
t0 = time.time()
for i, wp in enumerate(wps):
    tf = carla.Transform(wp.transform.location + carla.Location(z=2.0), carla.Rotation(yaw=wp.transform.rotation.yaw))
    lidar.set_transform(tf)
    for _ in range(3):
        world.tick()
    data = None
    while not q.empty(): data = q.get_nowait()
    if data is None: continue
    pts = np.frombuffer(data.raw_data, np.float32).reshape(-1, 4).copy()
    M = np.array(data.transform.get_matrix())            # 센서 → 월드
    xyz = pts[:, :3] @ M[:3, :3].T + M[:3, 3]
    chunks.append(np.c_[xyz, pts[:, 3]])
    if (i + 1) % 100 == 0:
        print(f"  {i + 1}/{len(wps)} scans, {sum(len(c) for c in chunks):,} pts, {time.time() - t0:.0f} s", flush=True)
lidar.stop()
P = np.concatenate(chunks)
key = np.floor(P[:, :3] / 0.2).astype(np.int64); key = key[:, 0] * 73856093 ^ key[:, 1] * 19349663 ^ key[:, 2] * 83492791
_, u = np.unique(key, return_index=True); P = P[u]
P[:, 1] *= -1                                             # CARLA 좌손 → map (y 반전)
n = len(P)
hdr = (f"VERSION 0.7\nFIELDS x y z intensity\nSIZE 4 4 4 4\nTYPE F F F F\nCOUNT 1 1 1 1\nWIDTH {n}\nHEIGHT 1\n"
       f"VIEWPOINT 0 0 0 1 0 0 0\nPOINTS {n}\nDATA binary\n")
with open(a.out, "wb") as f:
    f.write(hdr.encode()); f.write(P.astype(np.float32).tobytes())
print(f"pcd {n:,} points → {a.out}  (x {P[:,0].min():.0f}~{P[:,0].max():.0f}, y {P[:,1].min():.0f}~{P[:,1].max():.0f}, z {P[:,2].min():.1f}~{P[:,2].max():.1f})")
