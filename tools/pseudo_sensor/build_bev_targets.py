# 수정(2026-11-17): 사용자 지시 "언어 토큰이 LiDAR와 Radar 3D 정보를 생성하게 해야 한다" — 가상 센서 BEV 정답 미리 만들기(CPU 전용).
#   nuscenes_fusion_infos_{train,val}.pkl 의 모든 표본에 대해 융합 파이프라인 단계를 그대로 써서 점을 읽고
#     LoadPointsFromFile(키프레임) → LoadPointsFromMultiSweepsFusion(10 sweep) → LoadRadarPointsMultiSweeps(5 레이더 × 6 sweep)
#     → PointsRangeFilterFusion(x,y ±51.2, z [-5,3)) → BuildPseudoSensorBEVTargets
#   (7, 48, 48) float16 을 <out>/<token>.npy 로 저장한다. <out>/_meta.json 에 설정, <out>/prior_train.npz 에 train 칸별 평균(사전 분포 기준선:
#   점유 = 칸별 빈도, 회귀 = 점유 칸 평균)을 남긴다. 이미 있는 파일은 읽어 형식을 확인하고 건너뛴다(재개).
#   사용(저장소 루트, GPU 불필요):
#     OPENBLAS_CORETYPE=SkylakeX PYTHONPATH=. CUDA_VISIBLE_DEVICES="" python tools/pseudo_sensor/build_bev_targets.py \
#         --split train val --out data/nuscenes/pseudo_sensor_bev48 --workers 16
#   --limit N 은 스모크 전용(앞 N 개). 학습용 정답은 반드시 --limit 없이 전부 만든다(로더가 누락 표본에서 즉시 실패한다).
import argparse
import json
import os
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np

sys.path.insert(0, os.getcwd())
import projects.mmdet3d_plugin  # noqa: F401,E402  레지스트리(파이프라인 단계)
import tools.pseudo_sensor_register  # noqa: F401,E402
from mmcv import Config  # noqa: E402
from mmdet.datasets import build_dataset  # noqa: E402
from mmdet.datasets.pipelines import Compose  # noqa: E402

from projects.mmdet3d_plugin.models.pseudo_sensor.targets import (  # noqa: E402
    BuildPseudoSensorBEVTargets, TARGET_CHANNELS)

BASE_CFG = "configs/nuscenes/v2_teacher/stage1/train_e3_nuim_ddp4.py"   # 데이터셋 인자(클래스·data_root 등)만 빌린다
PC_RANGE = [-51.2, -51.2, -5.0, 51.2, 51.2, 3.0]
_G = {}


def _pipeline():
    return Compose([
        dict(type="LoadPointsFromFile", coord_type="LIDAR", load_dim=5, use_dim=5),
        dict(type="LoadPointsFromMultiSweepsFusion", sweeps_num=10, in_key="points", out_key="lidar_points"),
        dict(type="LoadRadarPointsMultiSweeps", sweeps_num=6, out_key="radar_points"),
        dict(type="PointsRangeFilterFusion", point_cloud_range=PC_RANGE, keys=["lidar_points", "radar_points"]),
    ])


def _points_array(p):
    return np.asarray(p.tensor.numpy() if hasattr(p, "tensor") else p, np.float32)


def _work(i):
    ds, pipe, build, out = _G["ds"], _G["pipe"], _G["build"], _G["out"]
    info = ds.get_data_info(i)
    tok = info["token"]
    path = os.path.join(out, f"{tok}.npy")
    if os.path.exists(path):
        t = np.load(path)
        if t.shape == (len(TARGET_CHANNELS), 48, 48) and np.isfinite(t).all():
            return tok, t.astype(np.float32), False
    r = pipe(info)
    if r is None:
        raise RuntimeError(f"파이프라인이 None 을 돌려줬다: {tok}")
    r["lidar_points"] = _points_array(r["lidar_points"])
    t = build({"lidar_points": r["lidar_points"], "radar_points": r["radar_points"]})["pseudo_sensor_target"]
    tmp = path + f".tmp{os.getpid()}.npy"
    np.save(tmp, t.astype(np.float16))
    os.replace(tmp, path)
    return tok, t.astype(np.float16).astype(np.float32), True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", nargs="+", default=["train", "val"])
    ap.add_argument("--out", default="data/nuscenes/pseudo_sensor_bev48")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="스모크 전용: 앞 N 개만")
    ap.add_argument("--stride", type=int, default=1, help="스모크 전용: K 개마다 1 개(여러 장면에 걸친 작은 표본)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    build = BuildPseudoSensorBEVTargets()
    meta = dict(build.meta(), lidar_sweeps=10, radar_sweeps=6, pc_range=PC_RANGE, dtype="float16",
                source="tools/pseudo_sensor/build_bev_targets.py (2026-11-17)")
    mp = os.path.join(a.out, "_meta.json")
    if os.path.exists(mp):
        old = json.load(open(mp))
        if {k: old.get(k) for k in meta if k != "source"} != {k: meta[k] for k in meta if k != "source"}:
            raise ValueError(f"{mp} 설정이 지금과 다르다 — 다른 폴더를 쓰거나 지우고 다시 만들 것: {old}")
    else:
        json.dump(meta, open(mp, "w"), indent=1)
    cfg = Config.fromfile(BASE_CFG)
    import multiprocessing as mpc
    for split in a.split:
        dcfg = dict(cfg.data.train if split == "train" else cfg.data.val)
        dcfg.update(type="NuScenes3DFusionDataset", ann_file=f"data/infos/nuscenes_fusion_infos_{split}.pkl",
                    pipeline=[], test_mode=True)
        ds = build_dataset(dcfg)
        _G.update(ds=ds, pipe=_pipeline(), build=build, out=a.out)
        idx = list(range(0, len(ds), max(1, a.stride)))
        n = len(idx) if a.limit <= 0 else min(a.limit, len(idx))
        t0 = time.time()
        occ_sum = np.zeros((len(TARGET_CHANNELS), 48, 48))
        reg_sum = np.zeros_like(occ_sum)
        made = 0
        with mpc.get_context("fork").Pool(a.workers) as pool:
            for k, (tok, t, new) in enumerate(pool.imap(_work, idx[:n], chunksize=4)):
                made += int(new)
                for c in (0, 1, 4):
                    occ_sum[c] += t[c]
                reg_sum[2:4] += t[2:4] * t[0:1]
                reg_sum[5:7] += t[5:7] * t[4:5]
                if (k + 1) % 500 == 0 or k + 1 == n:
                    el = time.time() - t0
                    print(f"[{split}] {k + 1}/{n} 새로 {made} — {el / 60:.1f} 분, 남은 {el / (k + 1) * (n - k - 1) / 60:.1f} 분", flush=True)
        if split == "train":
            prior = np.zeros_like(occ_sum)
            for c in (0, 1, 4):
                prior[c] = occ_sum[c] / n
            prior[2:4] = reg_sum[2:4] / np.maximum(occ_sum[0:1], 1)
            prior[5:7] = reg_sum[5:7] / np.maximum(occ_sum[4:5], 1)
            np.savez(os.path.join(a.out, "prior_train.npz" if a.limit <= 0 and a.stride <= 1 else f"prior_train_limit{n}_stride{a.stride}.npz"),
                     prior=prior.astype(np.float32), n=n)
        print(f"[{split}] 완료 {n} 표본(새로 {made}), 칸별 평균 점유 "
              f"lidar_any {occ_sum[0].mean() / n:.3f} lidar_obj {occ_sum[1].mean() / n:.3f} radar {occ_sum[4].mean() / n:.4f}",
              flush=True)


if __name__ == "__main__":
    main()
