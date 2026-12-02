# 수정(2026-11-12): B2D GRPO 보상(사용자 결정: (새 충돌 없음 1/0) × (GT 경로 진행 비율)) — 새 파일(기존 파일 무수정).
"""B2D GRPO 보상 r = 1[새 충돌 없음] × progress (CPU 전용, numpy + B2D 개방루프 평가기 함수).

평가기와 같은 충돌 판정(tools/mcmc_sft/gen_mcmc_targets_b2d.py 와 같은 호출):
  occupancy = PlanningMetric.get_label(boxes, attr[None]) 의 (차량 ∨ 보행자) 점유 (6, 200, 200)
     boxes = 평가 파이프라인 gt_bboxes_3d 에 models/head/sparse_head.py compute_planner_metric_stp3 의 remap(3·4 열 교환,
             yaw ← −yaw − π/2)을 한 값(remap_eval_boxes), attr = gt_attr_labels (A, 34).
  coll(x)[t] = PlanningMetric.evaluate_single_coll(x, occupancy, input_gt=False)[t]   (t = 0..5, 시점마다 독립: 자차 박스 위치 = x[t])
  새 충돌 = ∃t : coll(x)[t] ∧ ¬coll(GT)[t]   — 평가기 obj_box_col 이 GT 가 충돌한 시점을 빼는 것과 같은 규칙.
진행 비율(progress, 정의 — docs/b2d_grpo_20261112.md §3):
  P_0 = (0, 0)(라이다 원점 = 현재 자차), P_k = Σ_{i≤k} d_i (GT 시점별 변위 누적, k = 1..6), ℓ_k = ‖P_k − P_{k−1}‖, S = Σ_k ℓ_k.
  S < S_MIN(1.0 m)  → 정지 GT: progress = 1(어떤 궤적이든 진행 요구 없음; r = 새 충돌 없음 여부).
  아니면 x = 후보의 마지막 경유점(3 s). ℓ_k > 0 인 선분마다 t_k = clip(⟨x − P_{k−1}, P_k − P_{k−1}⟩ / ℓ_k², 0, 1),
      거리 d_k = ‖x − (P_{k−1} + t_k (P_k − P_{k−1}))‖, k* = argmin d_k(같으면 작은 k), s* = Σ_{i<k*} ℓ_i + t_{k*} ℓ_{k*},
      progress = clip(s* / S, 0, 1).  (사영이 폴리라인 밖으로 늘어나지 않으므로 끝을 지나면 1, 원점 뒤면 0.)
보상은 GT 마스크가 6 시점 모두 1 인 프레임에서만 정의한다(평가기도 fut_valid_flag 로 같은 프레임만 센다). 그 밖 프레임은 호출자가
  RL 없이 순전파·L_BC 만 한다(NAVSIM 의 "지표 캐시 없는 프레임" 과 같은 처리 — 표본을 버리지 않는다).
"""
import numpy as np

T = 6
S_MIN = 1.0          # [m] 정지 GT 문턱(이 저장소 splat 방향 손실·VAD 의 정지 판정 1.0 m 과 같은 값)
SEG_EPS = 1e-9       # [m] 길이 0 선분(GT 정지 구간)은 사영 후보에서 뺀다

_PM = None


def planning_metric():
    """B2D 개방루프 평가기 객체(프로세스마다 하나)."""
    global _PM
    if _PM is None:
        from projects.mmdet3d_plugin.models.loader.evaluation.planning.metric_stp3 import PlanningMetric
        _PM = PlanningMetric()
    return _PM


def remap_eval_boxes(boxes):
    """compute_planner_metric_stp3(remap_box=True) 와 같은 변환(복사본): 3·4 열 교환, yaw ← −yaw − π/2. (N, ≥7) → (N, 9) float32."""
    b = np.array(boxes, np.float64, copy=True)
    if b.ndim != 2 or b.shape[1] < 7:
        raise ValueError(f"boxes 모양 {b.shape}")
    w = b[:, 3].copy()
    b[:, 3] = b[:, 4]
    b[:, 4] = w
    b[:, 6] = -b[:, 6] - np.pi / 2
    if b.shape[1] < 9:
        b = np.concatenate([b, np.zeros((len(b), 9 - b.shape[1]))], 1)
    return b[:, :9].astype(np.float32)


def occupancy(boxes, attr, pm=None):
    """평가기 점유 (6, 200, 200) torch bool. boxes 는 remap_eval_boxes 뒤 값, attr (A, 34)."""
    import torch
    pm = pm or planning_metric()
    boxes = np.asarray(boxes, np.float32).reshape(-1, 9)
    attr = np.asarray(attr, np.float32).reshape(-1, 34)
    if len(boxes) != len(attr):
        raise ValueError(f"boxes {boxes.shape} 와 attr {attr.shape} 물체 수가 다르다")
    seg, ped = pm.get_label(torch.from_numpy(boxes.copy()), torch.from_numpy(attr.copy())[None])
    return torch.logical_or(seg, ped)[0]


def coll_steps(x, occ, pm=None):
    """평가기 evaluate_single_coll 그대로 — 시점별 자차 박스 충돌 (6,) bool."""
    import torch
    pm = pm or planning_metric()
    x = np.asarray(x, np.float32)
    if x.shape != (T, 2):
        raise ValueError(f"궤적 모양 {x.shape} ≠ ({T}, 2)")
    return pm.evaluate_single_coll(torch.from_numpy(x.copy()), occ, input_gt=False).cpu().numpy().astype(bool)


def progress_ratio(x_end, gt_traj, s_min=S_MIN):
    """끝점 x_end (2,) 의 GT 폴리라인 사영 호 길이 / GT 총 호 길이, [0,1]. → (progress, 정보 dict)."""
    P = np.concatenate([np.zeros((1, 2)), np.asarray(gt_traj, np.float64).reshape(-1, 2)], 0)
    seg = P[1:] - P[:-1]
    ell = np.linalg.norm(seg, axis=-1)
    S = float(ell.sum())
    if not np.isfinite(S):
        raise ValueError("GT 궤적에 비유한 값")
    if S < s_min:
        return 1.0, dict(S=S, stationary=True, s_star=0.0, k_star=-1, d=0.0)
    x = np.asarray(x_end, np.float64).reshape(2)
    if not np.isfinite(x).all():
        raise ValueError("후보 끝점에 비유한 값")
    best = None
    L0 = 0.0
    for k in range(len(seg)):
        if ell[k] > SEG_EPS:
            t = float(np.clip(np.dot(x - P[k], seg[k]) / ell[k] ** 2, 0.0, 1.0))
            d = float(np.linalg.norm(x - (P[k] + t * seg[k])))
            if best is None or d < best[0]:
                best = (d, k, L0 + t * ell[k])
        L0 += ell[k]
    d, k, s = best
    return float(np.clip(s / S, 0.0, 1.0)), dict(S=S, stationary=False, s_star=float(s), k_star=int(k), d=float(d))


def frame_rewards(cands, gt_traj, boxes, attr, pm=None):
    """한 프레임: 후보 (K, 6, 2) 누적 궤적(라이다, +y 전방) → dict(r (K,), no_new_coll (K,), progress (K,), new_coll_step (K, 6),
    first_new_coll (K,) (-1 = 없음), gt_coll (6,), S, stationary). boxes 는 remap_eval_boxes 뒤 값."""
    pm = pm or planning_metric()
    cands = np.asarray(cands, np.float64)
    gt = np.asarray(gt_traj, np.float64)
    if cands.ndim != 3 or cands.shape[1:] != (T, 2):
        raise ValueError(f"후보 모양 {cands.shape}")
    if not np.isfinite(cands).all():
        raise ValueError("후보에 비유한 값")
    occ = occupancy(boxes, attr, pm)
    gt_col = coll_steps(gt, occ, pm)
    K = len(cands)
    new = np.zeros((K, T), bool)
    prog = np.zeros(K)
    info = None
    for i in range(K):
        new[i] = coll_steps(cands[i], occ, pm) & ~gt_col
        prog[i], info = progress_ratio(cands[i, -1], gt)
    if info is None:
        _, info = progress_ratio(gt[-1], gt)
    no_new = ~new.any(1)
    first = np.where(new.any(1), new.argmax(1), -1)
    return dict(r=no_new.astype(np.float64) * prog, no_new_coll=no_new, progress=prog, new_coll_step=new,
                first_new_coll=first, gt_coll=gt_col, S=info["S"], stationary=bool(info["stationary"]))


# ---------------------------------------------------------------- 학습 루프의 CPU 작업자(spawn 풀)
def _worker_init(root):
    import os
    import sys
    import torch
    torch.set_num_threads(1)
    if root not in sys.path:
        sys.path.insert(0, root)
    os.chdir(root)
    planning_metric()


def score_job(job):
    """job = dict(key, frames=[dict(tok, cands, gt, boxes, attr)]) → dict(key, out={tok: frame_rewards(...)})."""
    pm = planning_metric()
    out = {}
    for f in job["frames"]:
        out[f["tok"]] = frame_rewards(f["cands"], f["gt"], f["boxes"], f["attr"], pm)
    return dict(key=job["key"], out=out)
