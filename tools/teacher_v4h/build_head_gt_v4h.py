# 수정(2026-12-03): 교사 v4H(v4 + 3D 회귀 머리) — 새 파일, CPU 전용. 머리 감독 정답 + 카메라 보정값을 token 별로 묶는다.
"""정답 원천 = 텍스트 정답과 같은 프로젝트 infos(data/infos/nuscenes_infos_{split}.pkl).
GT 후보 = 채점기(exist_geom / score_v4 _frame)와 같은 규칙: 10 검출 클래스(tg_common.DET) ∧ (LiDAR + 레이더 점) ≥ 1 ∧ 중심 거리 ≤ 50 m.
표본마다 저장(라이다 좌표):
  cls (n,) int64        DET 색인
  box (n,7) float32     x y z l w h yaw
  vel (n,2) float32     gt_velocity(비유한 = NaN → 속도 손실 제외)
  r_c (n,), r_near (n,) 중심 거리 · 가장 가까운 면 거리(geom_v4.surface_range — v4 Range 줄과 같은 정의)
  disp (n,3,2), disp_m (n,3)  1/2/3 s 누적 변위(gt_agent_fut_trajs 0.5 s 증분 누적, 그 시각까지 마스크 전부 유효일 때만 감독)
  calib: 카메라 이름 → (sensor2lidar R (3,3), t (3,), K (3,3)) float32
출력 data/vla_teacher/v4h/head_gt_{split}.pkl  (python build_head_gt_v4h.py --split train|val)"""
import argparse
import os
import pickle
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for p in ("tools/teacher_geometry_sensors", "tools/teacher_v4"):
    sys.path.insert(0, os.path.join(ROOT, p))
import tg_common as T  # noqa: E402
import geom_v4 as GV  # noqa: E402

MAX_R = 50.0          # exist_geom.MAX_R 와 같은 값
FUT_IDX = (1, 3, 5)   # common_v2.FUT_STEPS 와 같은 색인(0.5 s 증분 → 1/2/3 s)
OUT_DIR = os.path.join(ROOT, "data/vla_teacher/v4h")


def build(info):
    boxes = np.asarray(info["gt_boxes"], np.float64).reshape(-1, 7)
    names = np.asarray(info["gt_names"])
    npl = np.asarray(info["num_lidar_pts"]); npr = np.asarray(info["num_radar_pts"])
    r_all = np.hypot(boxes[:, 0], boxes[:, 1]) if len(boxes) else np.zeros(0)
    cand = np.where(np.isin(names, T.DET) & ((npl + npr) >= 1) & (r_all <= MAX_R))[0]
    vel = np.asarray(info["gt_velocity"], np.float64).reshape(-1, 2)[cand]
    F = np.asarray(info["gt_agent_fut_trajs"], np.float64)[cand] if len(cand) else np.zeros((0, 12, 2))
    M = np.asarray(info["gt_agent_fut_masks"])[cand] if len(cand) else np.zeros((0, 12))
    cum = np.cumsum(F, axis=1)
    disp = np.stack([cum[:, i] for i in FUT_IDX], 1) if len(cand) else np.zeros((0, 3, 2))
    disp_m = np.stack([(M[:, :i + 1] == 1).all(1) for i in FUT_IDX], 1) if len(cand) else np.zeros((0, 3), bool)
    calib = {}
    for name, c in info["cams"].items():
        calib[name] = (np.asarray(c["sensor2lidar_rotation"], np.float32), np.asarray(c["sensor2lidar_translation"], np.float32),
                       np.asarray(c["cam_intrinsic"], np.float32))
    return dict(cls=np.array([T.DET.index(n) for n in names[cand]], np.int64), box=boxes[cand].astype(np.float32),
                vel=vel.astype(np.float32), r_c=r_all[cand].astype(np.float32),
                r_near=np.array([GV.surface_range(b) for b in boxes[cand]], np.float32),
                disp=disp.astype(np.float32), disp_m=disp_m.astype(bool), calib=calib, scene=info["scene_token"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "val"], required=True)
    a = ap.parse_args()
    infos = pickle.load(open(os.path.join(ROOT, f"data/infos/nuscenes_infos_{a.split}.pkl"), "rb"))["infos"]
    out = {i["token"]: build(i) for i in infos}
    n = np.array([len(v["cls"]) for v in out.values()])
    os.makedirs(OUT_DIR, exist_ok=True)
    pickle.dump(out, open(os.path.join(OUT_DIR, f"head_gt_{a.split}.pkl"), "wb"), protocol=4)
    print(f"{a.split}: 표본 {len(out)} GT 합 {n.sum()} 표본당 평균 {n.mean():.1f} 최대 {n.max()} "
          f"속도 유효 {np.mean(np.concatenate([np.isfinite(v['vel']).all(1) for v in out.values()])):.3f}", flush=True)


if __name__ == "__main__":
    main()
