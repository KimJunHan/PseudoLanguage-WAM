"""문제 1 실험: 카메라 장착 조건(FOV/높이/pitch) sweep → 거리 추정 비율 Ẑ/Z 측정.

ego 정지, 전방 차선 위 표적 차량을 near→far 로 연속 이동(set_transform)시키며
각 프레임마다 HiP-AD 검출을 GT 와 매칭한다.
  조건 A: 카메라는 바뀌었는데 모델에는 기본 calib (실차의 '다른 차량' 상황)
  조건 B: 바뀐 카메라에 맞게 calib 재계산
조건마다 별도 HipadRunner (temporal instance bank 가 섞이지 않도록).

    python sweep.py --out results.csv                       # 전체 preset
    python sweep.py --configs base,f105 --conds A --out r.csv
    python sweep.py --summary results.csv                   # CSV 요약만
"""
import argparse
import os
import copy
import csv
import math
import queue

import numpy as np

import calib

# rig 전체(6캠)에 동일 변경 적용. CARLA 규약: pitch + = 상향.
PRESETS = {
    "base":    dict(),
    "f105":    dict(f_scale=1.05),     # 초점거리 +5% (FOV 축소)
    "f095":    dict(f_scale=0.95),
    "h+0.08":  dict(dz=0.08),          # 장착 높이 +5% (1.60 → 1.68)
    "h+0.30":  dict(dz=0.30),          # SUV 급
    "p+1":     dict(dpitch=1.0),
    "p-1":     dict(dpitch=-1.0),
}
VEH = {"car", "van", "truck"}
SEQ_GAP = 200        # 시퀀스 간 step 간격(10s) > instance bank max_time_interval(2s) → temporal 리셋


def make_rig(f_scale=1.0, dz=0.0, dpitch=0.0):
    cams = copy.deepcopy(calib.DEFAULT_CAMS)
    for c in cams.values():
        c["fov"] = math.degrees(2 * math.atan(math.tan(math.radians(c["fov"]) / 2) / f_scale))
        c["z"] += dz
        c["pitch"] += dpitch
    return cams


def lidar_to_front_depth(p_lidar, cam_x):
    """lidar 좌표 → 전방카메라 기준 종방향 거리 Z (ego x − cam_x), 횡방향 (ego y)."""
    ego = calib.LIDAR2EGO @ np.r_[p_lidar[:3], 1.0]
    return ego[0] - cam_x, ego[1]


def match(out, gt_lidar, gate_rel=0.25, gate_abs=2.0):
    """GT 와 xy 최근접 차량 검출. 반경 max(gate_abs, gate_rel*range) 안이면 매칭."""
    best, bd = None, np.inf
    rng = np.hypot(*gt_lidar[:2])
    for b, n, s in zip(out["boxes"], out["names"], out["scores"]):
        if n not in VEH:
            continue
        d = np.hypot(b[0] - gt_lidar[0], b[1] - gt_lidar[1])
        if d < bd:
            best, bd = (b, s), d
    if best is None or bd > max(gate_abs, gate_rel * rng):
        return None
    return best


def get_frame(q, frame):
    while True:
        im = q.get(timeout=10.0)
        if im.frame >= frame:
            return np.frombuffer(im.raw_data, np.uint8).reshape(im.height, im.width, 4)[:, :, :3].copy()


def run_config(world, runners, cfg_name, rig, args, step0, writer):
    import carla
    bp_lib = world.get_blueprint_library()
    cmap = world.get_map()
    sp = cmap.get_spawn_points()[args.spawn]
    actors = []
    try:
        ego = world.spawn_actor(bp_lib.find("vehicle.lincoln.mkz_2020"), sp)
        ego.set_simulate_physics(False)
        actors.append(ego)
        tgt = world.spawn_actor(bp_lib.find(args.target_bp),
                                carla.Transform(sp.location + carla.Location(z=-50)))
        tgt.set_simulate_physics(False)
        actors.append(tgt)

        qs = {}
        for name, c in rig.items():
            bp = bp_lib.find("sensor.camera.rgb")
            bp.set_attribute("image_size_x", str(calib.IMG_W))
            bp.set_attribute("image_size_y", str(calib.IMG_H))
            bp.set_attribute("fov", str(c["fov"]))
            t = carla.Transform(carla.Location(c["x"], c["y"], c["z"]),
                                carla.Rotation(pitch=c["pitch"], yaw=c["yaw"]))
            s = world.spawn_actor(bp, t, attach_to=ego)
            q = queue.Queue()
            s.listen(q.put)
            qs[name] = q
            actors.append(s)

        cb = {"A": calib.build(), "B": calib.build(rig)}
        wp0 = cmap.get_waypoint(sp.location)
        cam_x = rig["CAM_FRONT"]["x"]
        n_move = int(round((args.d_max - args.d_min) / args.step_m))
        dists = [args.d_min] * args.warmup + [args.d_min + i * args.step_m for i in range(n_move + 1)]

        for i, d in enumerate(dists):
            tf = wp0.next(d + cam_x)[0].transform
            tf.location.z += 0.05
            tgt.set_transform(tf)
            frame = world.tick()
            imgs = {n: get_frame(q, frame) for n, q in qs.items()}

            T = np.array(ego.get_transform().get_matrix())
            c_w = tgt.get_transform().transform(tgt.bounding_box.location)
            gt = calib.carla_to_lidar(T, [[c_w.x, c_w.y, c_w.z]])[0]
            gz, gy = lidar_to_front_depth(gt, cam_x)

            for cond, runner in runners.items():
                out = runner.infer(imgs, cb[cond], step0 + i, score_thr=args.score_thr)
                if i < args.warmup:
                    continue
                m = match(out, gt)
                row = dict(config=cfg_name, cond=cond, frame=i, gt_depth=gz, gt_lat=gy,
                           gt_range=float(np.hypot(gt[0], gt[1])))
                if m is not None:
                    b, s = m
                    dz_, dy_ = lidar_to_front_depth(b, cam_x)
                    row.update(det_depth=dz_, det_lat=dy_, score=float(s), ratio=dz_ / gz)
                writer.writerow(row)
            if i >= args.warmup and i % 20 == 0:
                print(f"  [{cfg_name}] Z={gz:5.1f}m lat={gy:+.2f}")
        return step0 + len(dists) + SEQ_GAP
    finally:
        for a in actors[::-1]:
            a.destroy()


FIELDS = ["config", "cond", "frame", "gt_depth", "gt_lat", "gt_range",
          "det_depth", "det_lat", "score", "ratio"]


def summarize(path, bins=(0, 15, 25, 35, 45, 55, 70)):
    rows = list(csv.DictReader(open(path)))
    keys = sorted({(r["config"], r["cond"]) for r in rows}, key=lambda k: (k[0] != "base", k))
    hdr = "config   cond " + "".join(f"{f'{lo}-{hi}m':>14s}" for lo, hi in zip(bins[:-1], bins[1:])) + "     all  recall"
    print("Ẑ/Z 평균 (괄호: 매칭 수)\n" + hdr)
    for cfg, cond in keys:
        rs = [r for r in rows if r["config"] == cfg and r["cond"] == cond]
        z = np.array([float(r["gt_depth"]) for r in rs])
        rt = np.array([float(r["ratio"]) if r["ratio"] else np.nan for r in rs])
        cells = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (z >= lo) & (z < hi) & ~np.isnan(rt)
            cells.append(f"{rt[m].mean():7.3f} ({m.sum():3d})" if m.any() else f"{'-':>13s}")
        ok = ~np.isnan(rt)
        allc = f"{rt[ok].mean():.3f}" if ok.any() else "-"
        print(f"{cfg:8s} {cond:4s} " + " ".join(f"{c:>13s}" for c in cells) + f"  {allc:>6s}  {ok.mean():.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default=",".join(PRESETS))
    ap.add_argument("--conds", default="A,B")
    ap.add_argument("--out", default="sweep_results.csv")
    ap.add_argument("--summary", metavar="CSV", help="CARLA 없이 기존 CSV 요약만 출력")
    ap.add_argument("--host", default=os.environ.get("CARLA_HOST", "localhost"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("CARLA_PORT", 2000)))
    ap.add_argument("--town", default="Town05")
    ap.add_argument("--spawn", type=int, default=0, help="spawn point index (직선 도로 권장)")
    ap.add_argument("--target-bp", default="vehicle.tesla.model3")
    ap.add_argument("--d-min", type=float, default=8.0)
    ap.add_argument("--d-max", type=float, default=60.0)
    ap.add_argument("--step-m", type=float, default=0.25, help="프레임당 이동량 (20Hz → 5 m/s)")
    ap.add_argument("--warmup", type=int, default=20, help="d_min 에서 정지한 채 temporal 워밍업 프레임")
    ap.add_argument("--score-thr", type=float, default=0.3)
    a = ap.parse_args()

    if a.summary:
        return summarize(a.summary)

    import carla
    from hipad_runner import HipadRunner

    conds = a.conds.split(",")
    # 12GB GPU 2장 → 조건별로 GPU 분산 (1장이면 같은 GPU)
    import torch
    ng = max(torch.cuda.device_count(), 1)
    runners = {c: HipadRunner(device=f"cuda:{i % ng}") for i, c in enumerate(conds)}
    client = carla.Client(a.host, a.port)
    client.set_timeout(60.0)
    world = client.load_world(a.town) if a.town else client.get_world()
    st = world.get_settings()
    st.synchronous_mode, st.fixed_delta_seconds = True, 1.0 / 20
    world.apply_settings(st)
    step = 0
    try:
        with open(a.out, "w", newline="") as f:
            w = csv.DictWriter(f, FIELDS)
            w.writeheader()
            for name in a.configs.split(","):
                rig = make_rig(**PRESETS[name])
                print(f"== {name}: {PRESETS[name] or 'default'}")
                step = run_config(world, runners, name, rig, a, step, w)
                f.flush()
    finally:
        st.synchronous_mode = False
        world.apply_settings(st)
    summarize(a.out)


if __name__ == "__main__":
    main()
