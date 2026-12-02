# 수정(2026-11-24): B2D GRPO 보상에 (1) GT(전문가) 경로 대비 횡 이탈 항, (2) 지나침(overshoot)을 벌하는 대칭 진행 항을 넣은 판 — 새 파일
#   (기존 tools/b2d/grpo/b2d_reward.py 무수정, import 만).
#   근거 (1): Dev10 폐쇄루프에서 GRPO 최종 모델이 경로 중심 왼쪽 1–2 m(차선 위)로 주행(25378·26405), 개방루프 조향 경로–자기 차선 중심선 거리가
#     SFT → GRPO 에서 6 m 0.53→0.60, 12 m 1.37→1.65 m 로 커짐. 기존 보상은 횡 이탈을 벌하지 않는다(docs/b2d_grpo_20261112.md §3·§8-3).
#   근거 (2)(검토 B): GRPO 의 L2 악화는 대부분 종방향 지나침 — val 끝점 비(‖계획 끝점‖/‖GT 끝점‖, GT 끝 > 5 m) 중앙값 0.99 → 1.06,
#     > 1.1 비율 23 → 38 %. 기존 진행 비율은 1 에서 잘려 지나침이 벌점 없음.
#   수정(2026-11-24): 검토 A — 끝 반직선 방향을 마지막 선분 방향으로 두면 정지 직전 수 cm 짜리 꼬리(뒤로 밀림, 각도 최대 ≈178°)가 방향을 정해
#     GT 를 따라 더 간 후보가 큰 D 를 받았다(val 이동 프레임의 11.9 % 가 마지막 선분 < 0.2 m). → 호 길이 ≥ 1 m 앞 점 → 끝점 방향으로(시작도 대칭).
#   설계 docs/b2d_grpo_lateral_20261124.md.
"""r = 1[새 충돌 없음] × p_sym × f_lat.

GT 경로 = P_0 = (0,0)(현재 자차) → P_1..P_6(GT 누적 변위) 폴리라인, 호 길이 S. 길이 ≤ SEG_EPS 인 선분(정지 구간)은 뺀다.
  양끝 반직선(ray): 끝 반직선은 끝점 P_end 에서 방향 u_f = (P_end − Q_f)/‖·‖, Q_f = 호 길이 S − RAY_ARC(1.0 m) 위치의 점.
                    시작 반직선은 P_0 에서 방향 u_b = (P_0 − Q_b)/‖·‖, Q_b = 호 길이 RAY_ARC 위치의 점(뒤쪽으로).
  S < S_MIN(1.0 m) 이면 정지 GT(기존 규칙): f_lat = 1, p_sym = 1(기존 progress = 1 과 같음).
f_lat = max(0, 1 − D / D0), D = mean_t d_t, d_t = 경유점 t 에서 {선분들, 두 반직선} 까지 최소 유클리드 거리. D0 = 1.0 m.
  가중 규칙: "1 m 로 지속된 횡 이탈 = 새 충돌 1 건"(둘 다 보상 0). GT 를 따라 빠르게/느리게 가는 후보는 D = 0, GT 회피 기동은 기준에 포함.
p_sym: 후보 끝점(3 s) x 의 GT 경로 호 길이 위치 s*(선분 사영, 끝을 지나면 끝 반직선 위 S + t) → 비 ρ = s*/S.
  p_sym = ρ (ρ ≤ 1),  max(0, 2 − ρ) (ρ > 1)  — 대칭 규칙: 2 배 지나침 = 진행 0 과 같은 점수, 1.3 배 = 0.7.
  ρ ≤ 1 쪽은 기존 progress_ratio 와 같은 사영 규칙(가장 가까운 선분, 같으면 앞 선분, 원점 뒤 0)이다. 끝 반직선은 선분보다 엄격히 가까울 때만 고른다.
  prog_sym=False 면 p_sym 대신 기존 progress(1 에서 자름)를 쓴다(대조용).
반환 dict 의 "progress" 는 기존 값 그대로(G3 감시가 B0 과 같은 정의로 비교하도록), 대칭 값은 "progress_sym", 비는 "prog_ratio".
"""
import os
import sys
from pathlib import Path

import numpy as np

_G = Path(os.path.abspath(__file__)).parents[1] / "grpo"
if str(_G) not in sys.path:
    sys.path.insert(0, str(_G))
import b2d_reward as RW  # noqa: E402  (tools/b2d/grpo/b2d_reward.py — 읽기만)

T = RW.T
S_MIN = RW.S_MIN
SEG_EPS = RW.SEG_EPS
LAT_D0 = 1.0          # [m] 이 평균 횡 이탈에서 보상 0(= 새 충돌 1 건과 같은 비용)
RAY_ARC = 1.0         # [m] 반직선 방향을 정하는 호 길이(끝에서 이만큼 앞 점 → 끝점)


def _point_at_arc(P, ell, s):
    """폴리라인 P (n+1, 2) 위 호 길이 s 위치의 점(0 ≤ s ≤ S)."""
    cs = np.concatenate([[0.0], np.cumsum(ell)])
    k = int(np.clip(np.searchsorted(cs, s, side="right") - 1, 0, len(ell) - 1))
    t = 0.0 if ell[k] <= SEG_EPS else float(np.clip((s - cs[k]) / ell[k], 0.0, 1.0))   # 길이 0 선분은 시작점 = 끝점
    return P[k] + t * (P[k + 1] - P[k])


class GTPath:
    """GT 경로(선분 + 견고한 양끝 반직선). S < s_min 이면 stationary."""

    def __init__(self, gt_traj, s_min=S_MIN, ray_arc=RAY_ARC):
        P = np.concatenate([np.zeros((1, 2)), np.asarray(gt_traj, np.float64).reshape(-1, 2)], 0)
        if not np.isfinite(P).all():
            raise ValueError("GT 궤적에 비유한 값")
        seg = P[1:] - P[:-1]
        ell = np.linalg.norm(seg, axis=-1)
        self.S = float(ell.sum())
        self.stationary = self.S < s_min
        if self.stationary:
            return
        ok = np.flatnonzero(ell > SEG_EPS)
        self.A, self.V, self.L = P[ok], seg[ok], ell[ok]
        self.cum0 = np.concatenate([[0.0], np.cumsum(ell)])[ok]           # 각 유효 선분 시작의 호 길이
        a = min(float(ray_arc), self.S)
        qf = _point_at_arc(P, ell, self.S - a)
        qb = _point_at_arc(P, ell, a)
        self.end = P[-1]
        uf, ub = self.end - qf, P[0] - qb
        nf, nb = np.linalg.norm(uf), np.linalg.norm(ub)
        if nf < 1e-6 or nb < 1e-6:
            raise ValueError(f"반직선 방향을 정할 수 없다(현 길이 {nf:.3g}, {nb:.3g} m, S {self.S:.3g})")
        self.uf, self.ub = uf / nf, ub / nb
        self.start = P[0]

    def dists(self, x):
        """x (n, 2) → (d (n,) 최소 거리, s_proj (n,) 호 길이 위치(끝 반직선이면 S + t, 시작 반직선이면 0))."""
        x = np.asarray(x, np.float64).reshape(-1, 2)
        if not np.isfinite(x).all():
            raise ValueError("후보에 비유한 값")
        rel = x[:, None, :] - self.A[None]
        t = np.clip((rel * self.V[None]).sum(-1) / (self.L ** 2)[None], 0.0, 1.0)
        dseg = np.linalg.norm(rel - t[..., None] * self.V[None], axis=-1)          # (n, K)
        k = dseg.argmin(1)                                                           # 같으면 앞 선분
        d = dseg[np.arange(len(x)), k]
        s = self.cum0[k] + t[np.arange(len(x)), k] * self.L[k]
        tf = np.maximum(((x - self.end) * self.uf).sum(-1), 0.0)
        df = np.linalg.norm(x - (self.end + tf[:, None] * self.uf), axis=-1)
        tb = np.maximum(((x - self.start) * self.ub).sum(-1), 0.0)
        db = np.linalg.norm(x - (self.start + tb[:, None] * self.ub), axis=-1)
        wf = df < d                                                                  # 엄격히 가까울 때만 반직선
        s = np.where(wf, self.S + tf, s)
        d = np.where(wf, df, d)
        wb = db < d
        s = np.where(wb, 0.0, s)
        d = np.where(wb, db, d)
        return d, s


def lateral_dists(x, gt_traj, s_min=S_MIN):
    """후보 경유점 x (n, 2) 각각의 GT 경로까지 거리 (n,) 와 stationary 여부. 정지 GT 면 (zeros, True)."""
    g = GTPath(gt_traj, s_min)
    if g.stationary:
        x = np.asarray(x, np.float64).reshape(-1, 2)
        if not np.isfinite(x).all():
            raise ValueError("후보에 비유한 값")
        return np.zeros(len(x)), True
    return g.dists(x)[0], False


def lateral_factor(D, d0=LAT_D0):
    """f_lat = max(0, 1 − D/d0). D ≥ 0."""
    D = np.asarray(D, np.float64)
    if (D < 0).any() or not np.isfinite(D).all():
        raise ValueError(f"D 이상값 {D}")
    return np.clip(1.0 - D / float(d0), 0.0, 1.0)


def progress_sym_from_ratio(rho):
    """p = ρ (ρ ≤ 1), max(0, 2 − ρ) (ρ > 1)."""
    rho = np.asarray(rho, np.float64)
    return np.where(rho <= 1.0, np.clip(rho, 0.0, 1.0), np.clip(2.0 - rho, 0.0, 1.0))


def progress_sym(x_end, gt_traj, s_min=S_MIN):
    """끝점 (2,) → (p_sym, ρ). 정지 GT → (1, nan)."""
    g = GTPath(gt_traj, s_min)
    if g.stationary:
        return 1.0, float("nan")
    _, s = g.dists(np.asarray(x_end, np.float64).reshape(1, 2))
    rho = float(s[0] / g.S)
    return float(progress_sym_from_ratio(rho)), rho


def frame_rewards_lateral(cands, gt_traj, boxes, attr, d0=LAT_D0, prog_sym=True, pm=None):
    """기존 frame_rewards 출력 + 횡·대칭 진행 항. r 은 no_new_coll × (progress_sym 또는 progress) × lat_factor 로 바뀐다.
    기존 키(progress, no_new_coll, …)는 기존 값 그대로. 추가 키: r_base, progress_sym, prog_ratio, lat_mean, lat_max, lat_factor (모두 (K,))."""
    out = RW.frame_rewards(cands, gt_traj, boxes, attr, pm)
    cands = np.asarray(cands, np.float64)
    K = len(cands)
    g = GTPath(gt_traj)
    lm, lx = np.zeros(K), np.zeros(K)
    ps, rho = np.ones(K), np.full(K, np.nan)
    if not g.stationary:
        for i in range(K):
            d, s = g.dists(cands[i])
            lm[i], lx[i] = d.mean(), d.max()
            rho[i] = s[-1] / g.S
        ps = progress_sym_from_ratio(rho)
    f = lateral_factor(lm, d0)
    prog = ps if prog_sym else out["progress"]
    out["r_base"] = out["r"]
    out["r"] = out["no_new_coll"].astype(np.float64) * prog * f
    out.update(progress_sym=ps, prog_ratio=rho, lat_mean=lm, lat_max=lx, lat_factor=f)
    return out


# ---------------------------------------------------------------- 학습 루프의 CPU 작업자(spawn 풀) — 기존 _worker_init 재사용
_worker_init = RW._worker_init


def score_job(job):
    """job = dict(key, d0, prog_sym, frames=[dict(tok, cands, gt, boxes, attr)]) → dict(key, out={tok: frame_rewards_lateral(...)})."""
    pm = RW.planning_metric()
    d0, ps = float(job["d0"]), bool(job["prog_sym"])
    out = {}
    for f in job["frames"]:
        out[f["tok"]] = frame_rewards_lateral(f["cands"], f["gt"], f["boxes"], f["attr"], d0, ps, pm)
    return dict(key=job["key"], out=out)
