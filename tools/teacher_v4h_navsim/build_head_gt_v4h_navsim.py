# 수정(2026-12-03): 교사 v4H NAVSIM 판 머리 정답 — 새 파일, CPU 전용. nuScenes build_head_gt_v4h.py 와 같은 열·같은 정의, 좌표 = v2 NAVSIM 교사 프레임.
"""원천 = 텍스트 정답과 같은 infos(navsim_navtrain.pkl), 표본 = v4 NAVSIM SFT 4 파일의 token 전부.
GT 후보(nuScenes '10 클래스 ∧ LiDAR+레이더 점 ≥ 1 ∧ ≤ 50 m' 의 NAVSIM 대응):
  NAVSIM 교사 7 클래스(navsim_teacher_common.NAV_TEACHER_CLASSES) ∧ 중심 거리 ≤ 50 m ∧ MergedPointCloud 상자 안 점 ≥ 1
  ∧ 전방 3 캠(L0·F0·R0) 시야 안(상자 꼭짓점 하나라도 1920×1080 영상에 깊이 > 0.1 m 로 투영).
  왜 시야 조건을 더하나: nuScenes 교사는 6 캠 360° 라 점 조건이 곧 '보이는 물체'다. NAVSIM 교사 입력은 전방 3 캠뿐이라 뒤쪽 물체는
  어떤 입력에도 없다 → 감독하면 머리가 영상에 근거 없는 물체를 배우게 된다. OpenScene 주석에는 점 수가 없어 원 점군에서 센다
  (레이더 없음 → LiDAR 만).
표본마다(교사 프레임): cls (n,) | box (n,7) x y z l w h yaw | vel (n,2) | r_c, r_near (n,) | disp (n,3,2), disp_m (n,3) 1/2/3 s 누적 변위
  | calib: 카메라 → (sensor2teacher R, t, K) | scene | n_lidar (n,) | (보고용) n_cand_all: 클래스·50 m 만 통과한 수
출력 data/vla_teacher/v4h_navsim/head_gt_navtrain.pkl + head_gt_stats.json
  (--text_dir 를 주면 텍스트 24 칸(Objects 8 + More 16)이 머리 GT 를 덮는 비율 = 텍스트 재현율 상한도 기록)"""
import argparse
import json
import os
import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common_v4_navsim as CN  # noqa: E402
import navsim_teacher_common as N  # noqa: E402

FUT_IDX = (1, 3, 5)
PARTS = ("foldA_train", "foldA_holdout", "foldB_train", "foldB_holdout")
_G = {}


def build(token):
    info = _G["by"][token]
    v = N.teacher_view(info, {})
    bl = np.asarray(info["gt_boxes"], np.float64).reshape(-1, 7)        # 라이다 프레임(점·시야 검사용)
    bt = np.asarray(v["gt_boxes"], np.float64).reshape(-1, 7)            # 교사 프레임(정답)
    names = np.asarray(v["gt_names"])
    r = np.hypot(bl[:, 0], bl[:, 1]) if len(bl) else np.zeros(0)
    pre = np.where(np.isin(names, CN.HEAD_CLASSES) & (r <= CN.HEAD_R_MAX))[0]
    npts = CN.points_in_boxes(CN.load_pcd_xyz(info["lidar_path"]), bl[pre]) if len(pre) else np.zeros(0, np.int64)
    fov = CN.in_cam_fov(info, bl[pre]) if len(pre) else np.zeros(0, bool)
    cand = pre[(npts >= 1) & fov]
    vel = np.asarray(v["gt_velocity"], np.float64).reshape(-1, 2)[cand]
    F = np.asarray(v["gt_agent_fut_trajs"], np.float64)[cand] if len(cand) else np.zeros((0, 12, 2))
    M = np.asarray(v["gt_agent_fut_masks"])[cand] if len(cand) else np.zeros((0, 12))
    cum = np.cumsum(F, axis=1)
    disp = np.stack([cum[:, i] for i in FUT_IDX], 1) if len(cand) else np.zeros((0, 3, 2))
    disp_m = np.stack([(M[:, :i + 1] == 1).all(1) for i in FUT_IDX], 1) if len(cand) else np.zeros((0, 3), bool)
    g = dict(cls=np.array([CN.HEAD_CLASSES.index(n) for n in names[cand]], np.int64), box=bt[cand].astype(np.float32),
             vel=vel.astype(np.float32), r_c=r[cand].astype(np.float32),
             r_near=np.array([CN.GV.surface_range(b) for b in bt[cand]], np.float32),
             disp=disp.astype(np.float32), disp_m=disp_m.astype(bool), calib=CN.teacher_calib(info), scene=info["log_name"],
             n_lidar=npts[(npts >= 1) & fov].astype(np.int32), box_index=cand.astype(np.int32),
             n_cand_all=int(len(pre)), n_no_pts=int((npts < 1).sum()), n_out_fov=int((~fov).sum()))
    return token, g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text_dir", default=os.path.join(CN.OUT_DIR, "sft"))
    ap.add_argument("--infos", default=CN.NAVTRAIN_PKL)
    ap.add_argument("--out", default=os.path.join(CN.OUT_DIR, "head_gt_navtrain.pkl"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=48)
    a = ap.parse_args()
    t0 = time.time()
    order = {}
    for part in PARTS:
        for k, l in enumerate(open(os.path.join(a.text_dir, f"{part}.jsonl"))):
            if a.limit and k >= a.limit:
                break
            r = json.loads(l)
            order[r["token"]] = (part, r["targets_v4"]["order_box_index"])
    infos = pickle.load(open(a.infos, "rb"))["infos"]   # 프로젝트 자체 생성 infos(v2 NAVSIM 교사와 같은 파일, 신뢰 경로)
    by = {}
    for i in infos:
        by.setdefault(i["token"], i)
    _G["by"] = by
    out = {}
    with Pool(a.workers) as pool:
        for k, (t, g) in enumerate(pool.imap_unordered(build, list(order), chunksize=64)):
            out[t] = g
            if (k + 1) % 10000 == 0:
                print(f"  {k + 1}/{len(order)} {time.time() - t0:.0f}s", flush=True)
    n = np.array([len(g["cls"]) for g in out.values()])
    if n.max() > 300:
        raise SystemExit(f"표본 GT 최대 {n.max()} > 쿼리 300 — 머리 쿼리 수 재검토 필요")
    cov = sum(len(set(order[t][1]) & set(g["box_index"].tolist())) for t, g in out.items())
    cov8 = sum(len(set(order[t][1][:8]) & set(g["box_index"].tolist())) for t, g in out.items())
    cls = np.concatenate([g["cls"] for g in out.values()])
    st = dict(samples=len(out), gt_total=int(n.sum()), gt_mean=float(n.mean()), gt_max=int(n.max()), zero_gt_frac=float((n == 0).mean()),
              vel_valid=float(np.mean(np.concatenate([np.isfinite(g["vel"]).all(1) for g in out.values()]))),
              class_counts={c: int((cls == i).sum()) for i, c in enumerate(CN.HEAD_CLASSES)},
              pre_filter_mean=float(np.mean([g["n_cand_all"] for g in out.values()])),
              dropped_no_lidar_mean=float(np.mean([g["n_no_pts"] for g in out.values()])),
              dropped_out_fov_mean=float(np.mean([g["n_out_fov"] for g in out.values()])),
              text_recall_ub_K24=cov / max(int(n.sum()), 1), text_recall_ub_K8=cov8 / max(int(n.sum()), 1),
              rule="7 교사 클래스 ∧ r ≤ 50 m ∧ LiDAR 점 ≥ 1 ∧ 전방 3 캠 시야(꼭짓점 투영)", seconds=round(time.time() - t0, 1))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    pickle.dump(out, open(a.out + ".tmp", "wb"), protocol=4)
    os.replace(a.out + ".tmp", a.out)
    json.dump(st, open(os.path.splitext(a.out)[0] + "_stats.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps(st, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
