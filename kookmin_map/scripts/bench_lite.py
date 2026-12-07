"""HiP-AD 경량화(재학습 없음) 변형별 속도·정확도 비교. 같은 CARLA 프레임을 모든 변형에 입력한다.

    python scripts/bench_lite.py --out logs/bench_lite.csv

시나리오: sweep.py 와 동일 (Town05, ego 정지, 전방 차선 표적 차량 8→60 m, 기본 rig, 기본 calib).
지표: 거리 비율 Ẑ/Z, 원본(full) 대비 거리 차, recall, 크기·yaw 오차, 추론 지연.
"""
import argparse
import csv
import math
import os
import queue
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import calib  # noqa: E402
from sweep import get_frame, lidar_to_front_depth, match  # noqa: E402

from hipad_runner import LITE_PRESETS as VARIANTS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=os.environ.get("CARLA_HOST", "localhost"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("CARLA_PORT", 2000)))
    ap.add_argument("--town", default="Town05")
    ap.add_argument("--spawn", type=int, default=0)
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--out", default="logs/bench_lite.csv")
    a = ap.parse_args()

    import carla
    import torch
    from hipad_runner import HipadRunner  # noqa: F811

    names = a.variants.split(",")
    runners = {n: HipadRunner(device="cuda:0", **VARIANTS[n]) for n in names}
    client = carla.Client(a.host, a.port)
    client.set_timeout(60.0)
    world = client.load_world(a.town)
    st = world.get_settings()
    st.synchronous_mode, st.fixed_delta_seconds = True, 1.0 / 20
    world.apply_settings(st)
    bp = world.get_blueprint_library()
    sp = world.get_map().get_spawn_points()[a.spawn]
    actors = []
    rows = []
    try:
        ego = world.spawn_actor(bp.find("vehicle.lincoln.mkz_2020"), sp)
        ego.set_simulate_physics(False)
        tgt = world.spawn_actor(bp.find("vehicle.tesla.model3"), carla.Transform(sp.location + carla.Location(z=-50)))
        tgt.set_simulate_physics(False)
        actors += [ego, tgt]
        qs = {}
        for n, c in calib.DEFAULT_CAMS.items():
            b = bp.find("sensor.camera.rgb")
            b.set_attribute("image_size_x", str(calib.IMG_W))
            b.set_attribute("image_size_y", str(calib.IMG_H))
            b.set_attribute("fov", str(c["fov"]))
            s = world.spawn_actor(b, carla.Transform(carla.Location(c["x"], c["y"], c["z"]),
                                                     carla.Rotation(pitch=c["pitch"], yaw=c["yaw"])), attach_to=ego)
            q = queue.Queue()
            s.listen(q.put)
            qs[n] = q
            actors.append(s)
        cb = calib.build()
        wp0 = world.get_map().get_waypoint(sp.location)
        cam_x = calib.DEFAULT_CAMS["CAM_FRONT"]["x"]
        ext = tgt.bounding_box.extent
        gt_lwh = (2 * ext.x, 2 * ext.y, 2 * ext.z)
        warm, d_min, d_max, step_m = 20, 8.0, 60.0, 0.25
        dists = [d_min] * warm + [d_min + i * step_m for i in range(int((d_max - d_min) / step_m) + 1)]
        for i, d in enumerate(dists):
            tf = wp0.next(d + cam_x)[0].transform
            tf.location.z += 0.05
            tgt.set_transform(tf)
            frame = world.tick()
            imgs = {n: get_frame(q, frame) for n, q in qs.items()}
            T = np.array(ego.get_transform().get_matrix())
            c_w = tgt.get_transform().transform(tgt.bounding_box.location)
            gt = calib.carla_to_lidar(T, [[c_w.x, c_w.y, c_w.z]])[0]
            gz, _ = lidar_to_front_depth(gt, cam_x)
            for n, r in runners.items():
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                out = r.infer(imgs, cb, i, score_thr=0.3)
                torch.cuda.synchronize()
                ms = (time.perf_counter() - t0) * 1000
                if i < warm:
                    continue
                row = dict(variant=n, frame=i, gt_depth=gz, ms=ms)
                # match() 는 (box, score) 반환. 크기 = box[3:6] (l,w,h: remap_box 규약)
                m = match(out, gt)
                if m is not None:
                    b, s = m
                    dz, _ = lidar_to_front_depth(b, cam_x)
                    l_, w_, h_ = b[3:6]
                    row.update(det_depth=dz, ratio=dz / gz, score=float(s),
                               err_l=l_ / gt_lwh[0] - 1, err_w=w_ / gt_lwh[1] - 1, err_h=h_ / gt_lwh[2] - 1,
                               yaw=float(b[6]))
                rows.append(row)
            if i >= warm and i % 40 == 0:
                print(f"  Z={gz:5.1f} m", flush=True)
    finally:
        st.synchronous_mode = False
        world.apply_settings(st)
        for x in actors[::-1]:
            x.destroy()

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    keys = ["variant", "frame", "gt_depth", "ms", "det_depth", "ratio", "score", "err_l", "err_w", "err_h", "yaw"]
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    summarize(a.out)


def summarize(path):
    import pandas as pd
    d = pd.read_csv(path)
    full = d[d.variant == "full"].set_index("frame")
    print(f"{'variant':8s} {'ms':>6s} {'Hz':>5s} {'recall':>6s} {'Ẑ/Z':>6s} {'|Δ vs full|':>11s} {'p95 Δ':>6s} "
          f"{'size err (l/w/h %)':>20s} {'score':>6s}")
    for n, g in d.groupby("variant", sort=False):
        g = g.set_index("frame")
        m = g.dropna(subset=["det_depth"])
        both = m.index.intersection(full.dropna(subset=["det_depth"]).index)
        dd = (m.loc[both, "det_depth"] - full.loc[both, "det_depth"]).abs()
        print(f"{n:8s} {g.ms.median():6.1f} {1000 / g.ms.median():5.1f} {len(m) / len(g):6.2f} {m.ratio.mean():6.3f} "
              f"{dd.mean():9.3f} m {dd.quantile(.95):5.2f}m "
              f"{100 * m.err_l.abs().mean():6.1f}/{100 * m.err_w.abs().mean():4.1f}/{100 * m.err_h.abs().mean():4.1f} "
              f"{m.score.mean():6.2f}")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--summary":
        summarize(sys.argv[2])
    else:
        main()
