# 수정(2026-12-02): NAVSIM·B2D 공통 GRPO 레시피(사용자 승인 12-02 17:3x "GRPO 단계 통일") — 새 파일. 설계·사전 등록 docs/grpo_unified_20261202.md.
"""데이터셋 무관 GRPO 구성 요소(순수 numpy, 모델·GPU 무관). 두 학습 루프(train_loop_navsim.py, train_loop_b2d.py)가 같은 함수를 부른다.

1) 탐색 잡음 축 pred_map_axis: 모델 자신이 이번 프레임에 예측한 지도(PlanMapMemoryInstanceBank.cache 가 둔 plan_map_pts·plan_map_scores,
   라이다 m, detach)에서, 각 모델 config 의 plan_diffusion 이 이미 쓰는 같은 규칙(lane_class_ids, score_thr, search_radius)으로
   경유점마다 가장 가까운 선 요소 선분의 접선을 종축으로 둔다(부호는 자차 축 접선과 같은 쪽). 반경 안에 선분이 없으면 그 경유점은
   자차 축(μ 접선, 정지면 데이터셋 전방 방향)으로 되돌린다. 정답 지도·PDM 중심선은 쓰지 않는다 → 두 데이터셋이 같은 정의.
2) 보상 형식 product_reward: r = Π_g s_g × Σ_c w_c s_c / Σ_c w_c (EPDMS 와 같은 꼴). 관문 항 s_g ∈ {0,1}(NAVSIM 0.5 포함 가능),
   연속 항 가중은 각 벤치마크 공식 가중. NAVSIM = nc·dac·ddc·tlc × (5 ep + 5 ttc + 2 lk + 2 hc + 2 ec)/16(EC 정의 안 되면 그 항 제외),
   B2D = 1[새 충돌 없음]·1[새 차로 이탈 없음] × progress (연속 항 하나, 가중 5 → 평균 = progress).
3) 이점 scene_advantage: 단계 판정(①②③④, NAVSIM·B2D 기존 규칙과 같음) → ① RLOO(std 로 나누지 않음) × 사전 시간 커널 w(j_f)
   (j_f = 관문 항이 처음 실패한 경유점, 없으면 w = 1; Σ_k w = T) · 축 가중 u = (1, 1). ② ④ 는 A = 0(④ 의 연속 성분 c 는 NAVSIM 전용
   PDM 중심선이 필요해 공통 정의가 없다 → 뺌). ③ 은 사람(GT) 궤적 안내 SFT L_g(가중 λ_g·min(1, r(GT))).
   G0 실측 커널·축 책임 표(NAVSIM 전용 실측)는 쓰지 않는다.
4) L_cls 목표 cls_target: softmax(ξ=0 보상/τ_c) — 무효 마스크가 있으면 그 프레임 L_cls 제외(NAVSIM rescore −999 규칙과 같음).
"""
import numpy as np

LAMBDA_G, TAU_C = 0.1, 0.1
EQ_TOL = 1e-6
W0, RHO_K, L_LEAD = 0.2, 0.8, 2          # 사전 시간 커널(NAVSIM advantage.prior_w 와 같은 상수 — 실측 G0 없이 고정)
MIN_MOVE = 0.05                          # 자차 축 정지 판정 [m/경유점] (ar1.ego_axis_basis 와 같음)
VARIANT = "U"


# ---------------------------------------------------------------- 1) 축
def ego_axis(mu, forward_heading, min_move=MIN_MOVE):
    """μ (..., T, 2) → (..., T, 2(lon, lat), 2(xy)). ar1.ego_axis_basis / b2d_policy.ego_axis_basis_b2d 와 같은 규칙,
    전부 정지인 모드만 forward_heading(NAVSIM 0 = +x, B2D π/2 = +y — 데이터셋 좌표 규약)."""
    mu = np.asarray(mu, np.float64)
    T_ = mu.shape[-2]
    if T_ < 2:
        raise ValueError("경유점이 2 개 이상이어야 한다")
    dv = np.empty_like(mu)
    dv[..., 0, :] = mu[..., 1, :] - mu[..., 0, :]
    dv[..., -1, :] = mu[..., -1, :] - mu[..., -2, :]
    if T_ > 2:
        dv[..., 1:-1, :] = 0.5 * (mu[..., 2:, :] - mu[..., :-2, :])
    n = np.linalg.norm(dv, axis=-1)
    th = np.arctan2(dv[..., 1], dv[..., 0])
    ft, fo = th.reshape(-1, T_), (n >= min_move).reshape(-1, T_)
    out = np.full_like(ft, forward_heading)
    for b in range(ft.shape[0]):
        ok = np.flatnonzero(fo[b])
        if len(ok) == 0:
            continue
        cur = ft[b, ok[0]]
        for j in range(T_):
            if fo[b, j]:
                cur = ft[b, j]
            out[b, j] = cur
    o = out.reshape(mu.shape[:-1])
    return np.stack([np.stack([np.cos(o), np.sin(o)], -1), np.stack([-np.sin(o), np.cos(o)], -1)], -2)


def map_segments(pts, scores, lane_class_ids, score_thr):
    """pts (Mi, P, 2) 라이다 m, scores (Mi, C) sigmoid → (A (S,2), D (S,2)) 선분 시작점·방향 벡터. plan_diffusion_map._segments 와 같은 선택
    (해당 클래스 최대 점수 ≥ thr 인 인스턴스, 길이 > 1e-6 선분)."""
    pts = np.asarray(pts, np.float64)
    sc = np.asarray(scores, np.float64)
    if pts.ndim != 3 or pts.shape[-1] != 2 or sc.ndim != 2 or sc.shape[0] != pts.shape[0]:
        raise ValueError(f"지도 모양 pts {pts.shape} scores {sc.shape}")
    if len(pts) == 0:
        return np.zeros((0, 2)), np.zeros((0, 2))
    inst = sc[:, list(lane_class_ids)].max(-1)
    keep = inst >= score_thr
    A = pts[keep, :-1].reshape(-1, 2)
    D = (pts[keep, 1:] - pts[keep, :-1]).reshape(-1, 2)
    ok = np.linalg.norm(D, axis=-1) > 1e-6
    return A[ok], D[ok]


def pred_map_axis(mu, pts, scores, lane_class_ids, score_thr, search_radius, forward_heading):
    """μ (K, T, 2) → (E (K, T, 2, 2), frac_map 지도 축을 쓴 경유점 비율). 위 1) 정의."""
    mu = np.asarray(mu, np.float64)
    E = ego_axis(mu, forward_heading)
    A, D = map_segments(pts, scores, lane_class_ids, score_thr)
    if len(A) == 0:
        return E, 0.0
    P = mu.reshape(-1, 2)
    L2 = (D ** 2).sum(-1)
    t = np.clip(((P[:, None] - A[None]) * D[None]).sum(-1) / L2[None], 0.0, 1.0)
    dist = np.linalg.norm(P[:, None] - (A[None] + t[..., None] * D[None]), axis=-1)       # (K·T, S)
    j = dist.argmin(1)                                                                  # 같으면 앞 색인(plan_diffusion_map 과 같음)
    near = dist[np.arange(len(P)), j] <= search_radius
    u = D[j] / np.sqrt(L2[j])[:, None]
    Ef = E.reshape(-1, 2, 2)
    s = np.sign((u * Ef[:, 0]).sum(-1))
    s[s == 0] = 1.0
    u = u * s[:, None]
    Em = np.stack([u, np.stack([-u[:, 1], u[:, 0]], -1)], 1)
    Ef = np.where(near[:, None, None], Em, Ef)
    return Ef.reshape(E.shape), float(near.mean())


# ---------------------------------------------------------------- 2) 보상
def product_reward(gates, soft, weights):
    """gates (K, n_g) ∈ [0,1], soft (K, n_c) (NaN = 정의 안 됨 → 그 항 값·가중 0), weights (n_c,) → r (K,)."""
    g = np.asarray(gates, np.float64)
    s = np.asarray(soft, np.float64)
    w = np.asarray(weights, np.float64)
    if g.ndim != 2 or s.ndim != 2 or s.shape[1] != len(w) or len(g) != len(s):
        raise ValueError(f"gates {g.shape} soft {s.shape} weights {w.shape}")
    if np.any(w < 0) or w.sum() <= 0:
        raise ValueError(f"weights {w}")
    nan = np.isnan(s)
    W = np.where(nan, 0.0, w[None])
    if np.any(W.sum(1) <= 0):
        raise ValueError("모든 연속 항이 정의되지 않은 후보")
    return g.prod(1) * (np.where(nan, 0.0, s) * W).sum(1) / W.sum(1)


def first_fail(fail_steps):
    """fail_steps (K, n_g) 각 관문 항이 처음 실패한 경유점(−1 = 실패 없음) → j_f (K,) (−1 = 없음)."""
    f = np.asarray(fail_steps, np.int64)
    big = np.where(f >= 0, f, np.iinfo(np.int64).max)
    m = big.min(1)
    return np.where(m == np.iinfo(np.int64).max, -1, m)


# ---------------------------------------------------------------- 3) 이점
def prior_w(jf, T, w0=W0, rho=RHO_K, L=L_LEAD):
    if jf < 0:
        return np.ones(T)
    if jf >= T:
        raise ValueError(f"j_f {jf} ≥ T {T}")
    k = np.arange(T)
    w = np.where(k <= jf + L, w0 + (1 - w0) * rho ** np.maximum(0, jf - k), w0)
    return w * (T / w.sum())


def rloo(x):
    x = np.asarray(x, np.float64)
    G = x.shape[-1]
    return x - (x.sum(-1, keepdims=True) - x) / (G - 1)


def stages(r):
    r = np.asarray(r, np.float64)
    M = r.shape[0]
    std_a = r.std(-1)
    allsame = r.std() <= EQ_TOL
    st = np.zeros(M, np.int64)
    for g in range(M):
        if std_a[g] > EQ_TOL:
            st[g] = 1
        elif not allsame:
            st[g] = 2
        elif r.mean() <= EQ_TOL:
            st[g] = 3
        else:
            st[g] = 4
    return st


def cls_target(r_det, invalid=False, tau_c=TAU_C):
    e = np.asarray(r_det, np.float64)
    if invalid or not np.isfinite(e).all():
        return np.zeros(len(e)), False
    z = np.exp(e / tau_c - (e / tau_c).max())
    return z / z.sum(), True


def scene_advantage(r_pol, jf_pol, r_det, mu_modes, T, human_traj=None, r_human=None, cls_invalid=False):
    """r_pol (M, G) 정책 표본 보상, jf_pol (M, G) 첫 관문 실패 경유점(−1 없음), r_det (n_modes,) ξ=0 보상, mu_modes (n_modes, T, 2) 라이다,
    human_traj (T, 2) 라이다(없으면 None), r_human = r(GT).
    → dict(stage (M,), A (M, G, T, 2), Ahat (M, G), w (M, G, T), Lg (dict|None), cls_target, cls_valid)."""
    r = np.asarray(r_pol, np.float64)
    jf = np.asarray(jf_pol, np.int64)
    M, G = r.shape
    if jf.shape != (M, G):
        raise ValueError(f"jf {jf.shape} ≠ {(M, G)}")
    st = stages(r)
    Ahat = np.zeros((M, G))
    W = np.ones((M, G, T))
    for g in range(M):
        if st[g] == 1:
            Ahat[g] = rloo(r[g])
            for i in range(G):
                W[g, i] = prior_w(int(jf[g, i]), T)
    A = (Ahat[..., None] * W)[..., None].repeat(2, -1)
    Lg = None
    if st[0] == 3 and human_traj is not None and r_human is not None and np.isfinite(r_human):
        tau = np.asarray(human_traj, np.float64)
        d = np.abs(np.asarray(mu_modes, np.float64) - tau[None]).sum((-1, -2))
        Lg = dict(source="human", r_star=float(r_human), weight=LAMBDA_G * min(1.0, float(r_human)), q_star=int(d.argmin()),
                  tau_star=tau, l1_to_qstar=float(d.min()))
    tgt, valid = cls_target(r_det, cls_invalid)
    return dict(stage=st, A=A, Ahat=Ahat, w=W, Lg=Lg, cls_target=tgt, cls_valid=valid)


# ---------------------------------------------------------------- B2D 차로 이탈 관문(새 이탈만 — 새 충돌과 같은 원칙)
def offlane_steps(cands, gt, lane_dist_fn, segs, d_off):
    """cands (K, T, 2), gt (T, 2) 라이다 → (K, T) bool: 경유점 t 에서 후보가 중심선 거리 > d_off 이고 GT 경유점은 ≤ d_off.
    중심선이 없으면(segs 0 개) 모두 False(정의 안 됨 → 관문 통과, 기록은 호출자)."""
    cands = np.asarray(cands, np.float64)
    if len(segs) == 0:
        return np.zeros(cands.shape[:2], bool)
    dg, _ = lane_dist_fn(np.asarray(gt, np.float64), segs)
    dc, _ = lane_dist_fn(cands, segs)
    return (dc > d_off) & (dg <= d_off)[None]
