#!/usr/bin/env python3
"""StradVision 문제 1 (mono 3D 거리 과소추정) 을 국민대 캠퍼스 3D 월드에서 다시 측정.
요인: 카메라 리그 {b2d (학습 리그), sonata (실차 DN8 리그: fov ≈ 85°, 높이 1.43 m)} × 보정 {A: B2D 기본 calib, B: 실제 리그로 다시 계산}
      × 도로 {flat (|경사| < 1 %), up (> +3 %), down (< −3 %), garage (지붕 있는 주차장 통로)}.
목표 차량을 ego 차로 앞 d_min → d_max 로 옮기며 Ẑ/Z (전방 카메라 기준 종방향 거리 비) 기록. 경사 도로는 ego·목표 모두 waypoint 자세(피치 포함)로 놓음.
소나타 리그는 해상도 1280×720 대신 같은 화각으로 1600×900 렌더 (fx/W 비 동일 = 실차 영상을 모델 입력 크기로 리사이즈한 것과 같음).
  python3 scripts/p1_kookmin.py --out logs/p1k.csv [--sites 3] [--rigs b2d,sonata]   (먼저 scripts/load_kookmin_world.py)
  python3 scripts/p1_kookmin.py --summary logs/p1k.csv"""
import argparse, copy, csv, math, os, queue, sys
import cv2
import numpy as np
import yaml
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import calib
from sweep import match, lidar_to_front_depth, get_frame

WB = 2.84            # 소나타 DN8 축거 → base_link(후륜축) 에서 차량 중심까지 WB/2
NAME = {"cam0": "CAM_FRONT", "cam1": "CAM_FRONT_RIGHT", "cam5": "CAM_FRONT_LEFT", "cam3": "CAM_BACK", "cam2": "CAM_BACK_RIGHT", "cam4": "CAM_BACK_LEFT"}


def sonata_cams():
    """sonata_6cam_calib.yaml → calib.DEFAULT_CAMS 형식 (CARLA 관례: 차량 중심 기준, y 오른쪽, yaw + 오른쪽)."""
    C = yaml.safe_load(open(os.path.join(ROOT, "sonata/sonata_6cam_calib.yaml")))
    lx, lz = 1.285, float(C["ins"]["lidar_height_above_ground_m"]); cams = {}
    for cam, nm in NAME.items():
        c = C["cameras"][cam]; p = c["camera_position_in_lidar"]; v = c["viewing_direction_deg"]
        cams[nm] = dict(x=lx + p[0] - WB / 2, y=-p[1], z=lz + p[2], pitch=v["pitch"], yaw=-v["yaw"],
                        fov=math.degrees(2 * math.atan(c["image_width"] / 2 / c["fx"])))
    return cams


def sonata_vcam():
    """해결안: 가상 카메라 정규화. 소나타 영상(1280 px / 85.7°) 가운데를 학습 화각(70°)만큼 잘라(≈ 967 px) 모델 입력 1600×900 으로 키움.
    = 소나타 위치에 70° 카메라를 낮은 해상도(rw × rh)로 렌더 → 업스케일. 후방(학습 110°)은 소나타 85.9° 보다 넓어 자를 수 없어 원본 유지."""
    cams = sonata_cams()
    for n, c in cams.items():
        ft = calib.DEFAULT_CAMS[n]["fov"]
        if ft >= c["fov"]: continue
        rw = 1280 * math.tan(math.radians(ft) / 2) / math.tan(math.radians(c["fov"]) / 2)
        c.update(fov=ft, rw=int(round(rw)), rh=int(round(rw * 9 / 16)))
    return cams


RIGS = {"b2d": lambda: copy.deepcopy(calib.DEFAULT_CAMS), "sonata": sonata_cams, "sonata_vcam": sonata_vcam}


def along(cmap, wp0, d):
    """wp0 진행방향 직선으로 d m 앞 점을 가장 가까운 차로에 붙임 (캠퍼스 xodr 은 도로 조각 연결이 없어 next() 가 몇 m 에서 끊김)."""
    import carla
    t = wp0.transform; f = t.get_forward_vector(); f.z = 0.0; n = math.hypot(f.x, f.y)
    loc = t.location + carla.Location(f.x / n * d, f.y / n * d, 0.0)
    wp = cmap.get_waypoint(loc, project_to_road=True, lane_type=carla.LaneType.Driving)
    if wp is None: return None
    dyaw = abs((wp.transform.rotation.yaw - t.rotation.yaw + 180) % 360 - 180)
    off = wp.transform.location.distance(carla.Location(loc.x, loc.y, wp.transform.location.z))
    return wp if dyaw < 10 and off < 1.0 else None


def find_sites(world, n, span=50.0):
    """직선 차로(앞 70 m 를 5 m 마다 붙였을 때 방위 차 < 6°, 횡 어긋남 < 0.6 m)를 경사·지붕으로 분류해 종류마다 n 곳 (서로 30 m 이상)."""
    import carla
    cmap = world.get_map(); out = {k: [] for k in ("flat", "up", "down", "garage")}
    for wp in cmap.generate_waypoints(4.0):
        if wp.lane_type != carla.LaneType.Driving: continue
        chain = [along(cmap, wp, d) for d in np.arange(5.0, span + 0.1, 5.0)]
        if any(c is None for c in chain): continue
        z = np.array([wp.transform.location.z] + [c.transform.location.z for c in chain])
        if np.abs(np.diff(z)).max() > 0.5: continue                 # 다른 층 차로에 붙은 경우
        g = (z[-1] - z[0]) / span; loc = wp.transform.location
        hits = world.cast_ray(loc + carla.Location(z=2.5), loc + carla.Location(z=40.0))
        roof = loc.z < -2.0 or any(h.location.z > loc.z + 2.5 for h in hits)   # B1 위 운동장 판은 한쪽 면이라 위로 쏜 ray 가 통과 → 높이로도 판정
        cls = "garage" if roof else ("flat" if abs(g) < 0.01 else "up" if g > 0.025 else "down" if g < -0.025 else None)
        if cls is None or len(out[cls]) >= n: continue
        if any(loc.distance(o[1].transform.location) < 30 for o in out[cls]): continue
        out[cls].append((g, wp))
    return out


def run_seq(world, runners, name, rig, wp0, a, step0, writer, meta):
    import carla
    bl = world.get_blueprint_library(); actors = []
    try:
        tf = wp0.transform; tf.location.z += 0.05
        ego = world.spawn_actor(bl.find("vehicle.lincoln.mkz_2020"), tf); ego.set_simulate_physics(False); actors.append(ego)
        tgt = world.spawn_actor(bl.find(a.target_bp), carla.Transform(tf.location + carla.Location(z=-50))); tgt.set_simulate_physics(False); actors.append(tgt)
        qs = {}
        for cn, c in rig.items():
            bp = bl.find("sensor.camera.rgb"); bp.set_attribute("image_size_x", str(c.get("rw", calib.IMG_W))); bp.set_attribute("image_size_y", str(c.get("rh", calib.IMG_H)))
            bp.set_attribute("fov", str(c["fov"]))
            s = world.spawn_actor(bp, carla.Transform(carla.Location(c["x"], c["y"], c["z"]), carla.Rotation(pitch=c["pitch"], yaw=c["yaw"])), attach_to=ego)
            q = queue.Queue(); s.listen(q.put); qs[cn] = q; actors.append(s)
        cb = {"A": calib.build(), "B": calib.build(rig)}; cam_x = rig["CAM_FRONT"]["x"]
        n_move = int(round((a.d_max - a.d_min) / a.step_m))
        dists = [a.d_min] * a.warmup + [a.d_min + i * a.step_m for i in range(n_move + 1)]
        for i, d in enumerate(dists):
            nx = along(world.get_map(), wp0, d + cam_x)
            if nx is None: break
            t2 = nx.transform; t2.location.z += 0.05; tgt.set_transform(t2)
            frame = world.tick(); imgs = {n: get_frame(q, frame) for n, q in qs.items()}
            imgs = {n: (cv2.resize(im, (calib.IMG_W, calib.IMG_H), interpolation=cv2.INTER_LINEAR) if im.shape[1] != calib.IMG_W else im) for n, im in imgs.items()}
            T = np.array(ego.get_transform().get_matrix()); c_w = tgt.get_transform().transform(tgt.bounding_box.location)
            gt = calib.carla_to_lidar(T, [[c_w.x, c_w.y, c_w.z]])[0]; gz, gy = lidar_to_front_depth(gt, cam_x)
            for cond, runner in runners.items():
                out = runner.infer(imgs, cb[cond], step0 + i, score_thr=a.score_thr)
                if i < a.warmup: continue
                m = match(out, gt)
                row = dict(meta, cond=cond, frame=i, gt_depth=gz, gt_lat=gy, gt_dz=float(gt[2]))
                if m is not None:
                    b, s = m; dz_, dy_ = lidar_to_front_depth(b, cam_x); row.update(det_depth=dz_, score=float(s), ratio=dz_ / gz)
                writer.writerow(row)
        print(f"  {name}: {len(dists)} frames", flush=True)
        return step0 + len(dists) + 200
    finally:
        for x in actors[::-1]: x.destroy()


FIELDS = ["rig", "road", "site", "grade", "cond", "frame", "gt_depth", "gt_lat", "gt_dz", "det_depth", "score", "ratio"]


def summarize(path, bins=(0, 15, 25, 35, 45, 61)):
    import pandas as pd
    df = pd.read_csv(path); df["bin"] = pd.cut(df.gt_depth, bins)
    print("Ẑ/Z 평균 (거리 구간별), recall = 매칭 비율")
    g = df.groupby(["rig", "cond", "road"])
    t = df.pivot_table(index=["rig", "cond", "road"], columns="bin", values="ratio", aggfunc="mean", observed=False).round(3)
    t["all"] = g.ratio.mean().round(3); t["recall"] = g.ratio.apply(lambda r: r.notna().mean()).round(2); t["grade%"] = (g.grade.mean() * 100).round(1)
    print(t.to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="logs/p1k.csv"); ap.add_argument("--summary"); ap.add_argument("--port", type=int, default=2100)
    ap.add_argument("--rigs", default="b2d,sonata"); ap.add_argument("--conds", default="A,B"); ap.add_argument("--sites", type=int, default=3)
    ap.add_argument("--target-bp", default="vehicle.tesla.model3"); ap.add_argument("--d-min", type=float, default=8.0)
    ap.add_argument("--d-max", type=float, default=60.0); ap.add_argument("--step-m", type=float, default=0.5); ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--score-thr", type=float, default=0.3); ap.add_argument("--roads", default="flat,up,down,garage"); a = ap.parse_args()
    if a.summary: return summarize(a.summary)
    import carla, torch
    from hipad_runner import HipadRunner
    client = carla.Client("localhost", a.port); client.set_timeout(60.0); world = client.get_world()
    sites = find_sites(world, a.sites); print({k: [round(g * 100, 1) for g, _ in v] for k, v in sites.items()}, flush=True)
    ng = max(torch.cuda.device_count(), 1); conds = a.conds.split(",")
    runners = {c: HipadRunner(device=f"cuda:{i % ng}") for i, c in enumerate(conds)}
    st = world.get_settings(); st.synchronous_mode, st.fixed_delta_seconds = True, 1.0 / 20; world.apply_settings(st)
    step = 0
    try:
        with open(a.out, "w", newline="") as f:
            w = csv.DictWriter(f, FIELDS); w.writeheader()
            for rn in a.rigs.split(","):
                rig = RIGS[rn]()
                for road, lst in sites.items():
                    if road not in a.roads.split(","): continue
                    for k, (g, wp) in enumerate(lst):
                        step = run_seq(world, runners, f"{rn}/{road}{k}", rig, wp, a, step, w, dict(rig=rn, road=road, site=k, grade=g)); f.flush()
    finally:
        st.synchronous_mode = False; st.fixed_delta_seconds = None; world.apply_settings(st)
    summarize(a.out)


if __name__ == "__main__":
    main()
