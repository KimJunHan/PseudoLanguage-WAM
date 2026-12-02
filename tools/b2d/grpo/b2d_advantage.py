# 수정(2026-11-12): B2D GRPO 그룹 상대 이점·단계 판정·L_g·L_cls 목표 — 새 파일. NAVSIM tools/navsim/grpo/advantage.py(무수정)의 축소판.
"""보상 → 단계 ①–④, A_{i,k,a}, L_g·L_cls 목표 (NAVSIM 설계 docs/c3_grpo_design.md §4–§8 의 B2D 축소판, docs/b2d_grpo_20261112.md §5).

후보 순서(train_loop 와 같음): [ξ=0 48 모드, 상위 M 모드 × G 표본(모드 순, 표본 순)].
단계(NAVSIM §7 과 같은 규칙, 판정은 정책 M×G 표본 보상만, "같다" = 표준편차 ≤ 1e-6):
  ① 앵커(모드) 안 G 표본 보상에 분산 있음 → RLOO Â_i = r_i − mean_{j≠i} r_j (std 로 나누지 않음, NAVSIM 과 같음)
  ② 앵커 안 붕괴, 장면 M×G 에는 분산 → μ 에 RL 항 없음(모드 선택은 L_cls)
  ③ 장면 M×G 보상이 모두 0 → 안내 SFT L_g = λ_g · min(1, r*) · ‖μ_{q*} − τ*‖₁ / 6, τ* = GT(사람) 궤적, r* = r(GT)(정의상 1),
     q* = argmin_q ‖μ_q − τ*‖₁ (48 모드). NAVSIM 의 PDM-Closed 우선 → 사람 대체에서 B2D 에는 PDM 이 없으므로 사람만.
  ④ 장면 M×G 가 모두 같고 > 0(동점 성공) → NAVSIM 은 연속 성분 c(전방 물체 거리·차선 이탈)를 쓰지만 B2D 평가기에 대응 성분이 없다
     → A = 0(기록만). 축소판.
가중: (a) 시간 커널·(b) 축 책임은 쓰지 않는다(w = u = 1). 이유: NAVSIM 규칙상 커널·u 는 G0 민감도 실측으로만 확정하고, B2D 는 실패 유형이
  충돌 하나라 축 책임 표가 정의되지 않는다. 그래서 RL 항은 비편향 RLOO(NAVSIM B1 과 같은 형식)다.
변형: Full(①+③, ②④ 는 RL 없음) | B1(① 만) | C1(RL·L_g 없음, L_cls + L_BC 만).
L_cls: 48 모드 ξ=0 보상의 softmax(τ_c = 0.1) 목표 — 선택 점수(공유 분류 logit, rescore 전)에 교차 엔트로피(학습 쪽).
"""
import numpy as np

T = 6
LAMBDA_G, TAU_C = 0.1, 0.1
EQ_TOL = 1e-6
N_MODE = 48
VARIANTS = ("Full", "B1", "C1")


def rloo(x):
    x = np.asarray(x, np.float64)
    G = x.shape[-1]
    return x - (x.sum(-1, keepdims=True) - x) / (G - 1)


def cls_target(r48, tau_c=TAU_C):
    e = np.asarray(r48, np.float64)
    if e.shape != (N_MODE,):
        raise ValueError(f"r48 모양 {e.shape}")
    if not np.isfinite(e).all():
        raise ValueError("ξ=0 보상에 비유한 값")
    z = e / tau_c
    z = np.exp(z - z.max())
    return z / z.sum()


def stages(r):
    """r (M, G) → stage (M,) ∈ {1,2,3,4}."""
    r = np.asarray(r, np.float64)
    M, _ = r.shape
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


def scene_advantage(out, M, G, mu48, gt_traj, variant="Full"):
    """out = reward.frame_rewards 출력(후보 48 + M·G). → dict(stage, A (M,G,6,2), Ahat (M,G), Lg, cls_target)."""
    if variant not in VARIANTS:
        raise ValueError(f"변형 {variant}")
    r_all = np.asarray(out["r"], np.float64)
    if len(r_all) != N_MODE + M * G:
        raise ValueError(f"후보 {len(r_all)} ≠ {N_MODE} + {M}×{G}")
    r = r_all[N_MODE:].reshape(M, G)
    st = stages(r)
    Ahat = np.zeros((M, G))
    if variant in ("Full", "B1"):
        for g in range(M):
            if st[g] == 1:
                Ahat[g] = rloo(r[g])
    A = np.repeat(np.repeat(Ahat[..., None, None], T, 2), 2, 3)
    Lg = None
    if variant == "Full" and st[0] == 3:
        tau = np.asarray(gt_traj, np.float64)
        r_star = 1.0                                   # GT: 새 충돌 정의상 없음, 진행 = 1 (reward.progress_ratio(gt[-1], gt) = 1)
        d = np.abs(np.asarray(mu48, np.float64) - tau[None]).sum((-1, -2))
        Lg = dict(source="human", r_star=r_star, weight=LAMBDA_G * min(1.0, r_star), q_star=int(d.argmin()), tau_star=tau,
                  l1_to_qstar=float(d.min()))
    return dict(stage=st, A=A, Ahat=Ahat, Lg=Lg, cls_target=cls_target(r_all[:N_MODE]), r_policy=r)
