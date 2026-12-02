# 수정(2026-11-25): B2D GRPO 횡 항 v2 — 모드 선택 목표에 조향 경로(spat-2m) 횡 이탈을 넣는 보상 작업자. 새 파일
#   (tools/b2d/grpo_lateral/b2d_reward_lateral.py·tools/b2d/grpo/b2d_reward.py 무수정, import 만). 설계 docs/b2d_grpo_lateral_v2_20261125.md.
#   근거(진단 §1): 11-24 런의 spat-2m GT 경로 횡 거리 악화(0.2047 → 0.2237 m) 중 모드 번호와 무관한 분해로 선택 손해(선택 D − 48 모드 최솟값)
#     증가가 +0.0155 m(82 %), 모드 집합 자체(최솟값) 악화는 +0.0034 m(18 %)이고 48 모드 평균 D 는 오히려 0.2307 → 0.2263 으로 좋아졌다.
#     즉 조향 경로를 흔든 것은 회귀가 아니라 선택이다. 선택 점수는 L_cls(목표 = 48 모드 temp-2hz ξ=0 보상의 softmax)만이 RL 쪽에서 움직이는데,
#     그 목표에 배포 경로인 spat-2m 은 들어 있지 않았다.
"""v2 의 한 가지 변경: L_cls 목표에 쓰는 48 모드 ξ=0 보상만

    r_sel,q = r_q × f_spat,q,   f_spat,q = max(0, 1 − D_spat,q / D0),   q = 0..47

로 바꾼다. r_q 는 11-24 보상(1[새 충돌 없음] × p_sym × f_lat(temp-2hz 모드 q)) 그대로, D_spat,q 는 모드 q 의 spat-2m 회귀 누적 경로 6 점에서
GT 경로(b2d_reward_lateral.GTPath — 개방루프 판정 지표 gtD_spat 와 같은 거리)까지 거리 평균, D0 = lat_d0(1 m, 11-24 와 같은 값). 정지 GT 면 f_spat = 1.
정책 표본(48 이후 M·G 후보)의 보상·단계·RLOO 이점·L_g 와 반환 dict 의 기존 키("r" 포함)는 11-24 와 비트 동일하다.
추가 키: spat_lat_mean48 (48,), spat_lat_factor48 (48,), r_sel48 (48,).
"""
import os
import sys
from pathlib import Path

import numpy as np

_L = Path(os.path.abspath(__file__)).parents[1] / "grpo_lateral"
if str(_L) not in sys.path:
    sys.path.insert(0, str(_L))
import b2d_reward_lateral as RL  # noqa: E402  (tools/b2d/grpo_lateral/b2d_reward_lateral.py — 읽기만)

N_MODE = 48
T = RL.T


def spat_lateral48(spat48, gt_traj, d0):
    """spat48 (48, 6, 2) 누적 → (D (48,), f (48,)). 정지 GT → (0, 1)."""
    s = np.asarray(spat48, np.float64)
    if s.shape != (N_MODE, T, 2):
        raise ValueError(f"spat48 모양 {s.shape} ≠ ({N_MODE}, {T}, 2)")
    if not np.isfinite(s).all():
        raise ValueError("spat48 에 비유한 값")
    g = RL.GTPath(gt_traj)
    if g.stationary:
        return np.zeros(N_MODE), np.ones(N_MODE)
    D = g.dists(s.reshape(-1, 2))[0].reshape(N_MODE, T).mean(1)
    return D, RL.lateral_factor(D, d0)


def frame_rewards_lateral_v2(cands, gt_traj, boxes, attr, spat48, d0=RL.LAT_D0, prog_sym=True, pm=None):
    out = RL.frame_rewards_lateral(cands, gt_traj, boxes, attr, d0, prog_sym, pm)
    if len(out["r"]) < N_MODE:
        raise ValueError(f"후보 {len(out['r'])} < {N_MODE} — 앞 48 개가 ξ=0 모드여야 한다")
    D, f = spat_lateral48(spat48, gt_traj, d0)
    out.update(spat_lat_mean48=D, spat_lat_factor48=f, r_sel48=np.asarray(out["r"][:N_MODE], np.float64) * f)
    return out


_worker_init = RL._worker_init


def score_job(job):
    """job = dict(key, d0, prog_sym, frames=[dict(tok, cands, gt, boxes, attr, spat48)]) → dict(key, out={tok: ...})."""
    pm = RL.RW.planning_metric()
    d0, ps = float(job["d0"]), bool(job["prog_sym"])
    out = {}
    for f in job["frames"]:
        out[f["tok"]] = frame_rewards_lateral_v2(f["cands"], f["gt"], f["boxes"], f["attr"], f["spat48"], d0, ps, pm)
    return dict(key=job["key"], out=out)
