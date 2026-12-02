# 수정(2026-11-12): B2D GRPO 정책(AR(1) 가우시안 출력 섭동) — 새 파일. NAVSIM tools/navsim/grpo/ar1.py(무수정)를 그대로 import 하고
#   B2D 에서 달라지는 것(경유점 6 개, 라이다 +y 전방, 차선 중심선 없음 → 자차 접선 축)만 여기 둔다.
"""B2D 정책: τ_j = μθ,j + Σ_a σ_{a,j} ξ_{j,a} e_{a,j},  ξ = AR(1)(ρ = 0.8),  j = 0..5 (0.5 s 간격, 3 s).

μθ = ("temp","2hz") 묶음의 회귀 궤적(평가기가 채점하는 궤적, 누적, 라이다 프레임 +y 전방).
축 e: NAVSIM 의 PDM 차선 중심선은 B2D 에 없다 → NAVSIM 대조 R 과 같은 "경유점별 μ 접선" 축(ar1.ego_axis_basis 와 같은 규칙).
  다만 모든 경유점이 정지(차분 < 0.05 m)면 NAVSIM 은 +x(NAVSIM 전방)를 쓰는데 B2D 전방은 +y 다 → 기본 heading = +y(π/2).
  ar1.ego_axis_basis 를 그대로 부르면 정지 모드의 종축 σ(0.15) 가 B2D 의 횡방향에 걸린다(그래서 이 판을 따로 둔다).
σ: NAVSIM 사전 고정 표의 처음 6 행(σ_lon,j = κ·0.15·√(j+1), σ_lat,j = κ·0.05·√(j+1) — 경유점 간격 0.5 s 가 같다).
손실·KL·η RNG: ar1 함수 그대로(모두 경유점 수를 배열 모양에서 읽는다). η = default_rng([seed, step, token_hash, mode]) (G, 6, 2).
"""
import os
import sys
from pathlib import Path

import numpy as np

_NAV = Path(os.path.abspath(__file__)).parents[2] / "navsim" / "grpo"
if str(_NAV) not in sys.path:
    sys.path.insert(0, str(_NAV))
import ar1  # noqa: E402  (tools/navsim/grpo/ar1.py — 읽기만)

T = 6
RHO = ar1.RHO
SIGMA_REF = ar1.SIGMA_REF
FORWARD_HEADING = np.pi / 2      # B2D 라이다 계획 좌표 전방 = +y


def sigma_table(kappa):
    return ar1.sigma_table(kappa, T)


def ego_axis_basis_b2d(mu_lidar, min_move=0.05, default_heading=FORWARD_HEADING):
    """ar1.ego_axis_basis 와 같은 규칙(내부 중앙 차분, 끝 전·후방 차분, 정지 경유점은 앞쪽 유효 접선 → 없으면 뒤쪽 첫 유효 접선),
    전부 정지인 모드만 default_heading(+y). 반환 (..., T, 2(axis: lon, lat), 2(xy)), lat = lon 의 왼쪽 법선."""
    mu = np.asarray(mu_lidar, np.float64)
    T_ = mu.shape[-2]
    if T_ < 2:
        raise ValueError("경유점이 2 개 이상이어야 접선을 정의할 수 있다")
    dv = np.empty_like(mu)
    dv[..., 0, :] = mu[..., 1, :] - mu[..., 0, :]
    dv[..., -1, :] = mu[..., -1, :] - mu[..., -2, :]
    if T_ > 2:
        dv[..., 1:-1, :] = 0.5 * (mu[..., 2:, :] - mu[..., :-2, :])
    n = np.linalg.norm(dv, axis=-1)
    th = np.arctan2(dv[..., 1], dv[..., 0])
    flat_th, flat_ok = th.reshape(-1, T_), (n >= min_move).reshape(-1, T_)
    flat_o = np.full_like(flat_th, default_heading)
    for b in range(flat_th.shape[0]):
        ok = np.flatnonzero(flat_ok[b])
        if len(ok) == 0:
            continue
        cur = flat_th[b, ok[0]]
        for j in range(T_):
            if flat_ok[b, j]:
                cur = flat_th[b, j]
            flat_o[b, j] = cur
    out = flat_o.reshape(mu.shape[:-1])
    E = np.stack([np.stack([np.cos(out), np.sin(out)], -1), np.stack([-np.sin(out), np.cos(out)], -1)], -2)
    return E


def policy_candidates(mu48, top, tok, sig, run_seed, step, G):
    """μ48 (48, 6, 2) numpy(detach) → (cands (48 + M·G, 6, 2) = [ξ=0 48 모드, 상위 M 모드 × G 표본], E48 (48,6,2,2), eta (M,G,6,2))."""
    E = ego_axis_basis_b2d(mu48)
    eta = np.stack([ar1.sample_eta(run_seed, step, tok, int(q), G, T) for q in top])
    tau = np.stack([ar1.sample_tau(mu48[q], E[q], sig, eta[m]) for m, q in enumerate(top)])
    return np.concatenate([mu48, tau.reshape(-1, T, 2)], 0), E, eta


def top_modes(logits, M):
    """선택 점수(분류 logit, rescore 없음) 내림차순 상위 M, 같으면 색인 오름차순."""
    lg = np.asarray(logits, np.float64)
    return np.lexsort((np.arange(len(lg)), -lg))[:M]
