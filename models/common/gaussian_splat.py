# 수정(2026-11-10): 사용자 결정 "선택적 Gaussian splatting(가·나·다) 구현" — 공용 2D Gaussian splatting 함수(새 파일, 순수 함수·매개변수 없음).
#   쓰는 곳(모두 옵션, 기본 끔 — 끄면 이 파일은 불리지 않는다):
#     가  models/head/motion_planning/plan_decoder.py  SparsePlanDecoder.rescore_splat (rescore_mode="splat", 추론 전용)
#     나  models/decoder/noise_t/plan_diffusion_map.py MapAlignedPlanTruncatedDiffusion (noise_mode="splat", 확산 잡음)
#     다  models/decoder/unified_decoder.py           SparseOneDecoder.loss_plan_splat (plan_splat_loss=dict(...), 학습 손실)
#
#   "splatting" = 각 요소(지도 점·물체 박스)를 (평균 μ, 공분산 Σ, 가중치 w) 인 2D Gaussian 으로 놓고, BEV 격자에 그리는 대신
#   질의점(경유점)에서 혼합 밀도를 해석적으로 계산한다(격자 렌더링과 같은 값을 격자 양자화·격자 범위 없이 얻고, 질의점 수 × 요소 수만큼만 계산).
#   "선택적" = 가중치 w 에 신뢰 확률 c(예측 점수 ≥ 기존 문턱이면 그 점수, 미달이면 0; 정답이면 유효 마스크)를 곱한다.
#
#   (1) 박스 → Gaussian: 길이 ℓ(진행 방향, box[W] 축 = 지역 x)·폭 w 직사각형 위 균등분포의 2차 모멘트 Σ = R(ψ) diag(ℓ²/12, w²/12) R(ψ)ᵀ
#       (box3d_to_corners 와 같은 축 규약: box[W] 가 지역 x, ψ = yaw).
#   (2) 두 박스의 Minkowski 합(= "자차 중심이 이 영역에 들면 충돌") → Gaussian: 타원 Minkowski 합의 trace 최소 외접 근사
#       Σ = (1 + 1/p) Σ_A + (1 + p) Σ_B,  p = sqrt(tr Σ_A / tr Σ_B)  (Kurzhanski & Vályi, Ellipsoidal Calculus, 1997).
#       1차원에서는 정확하다: 반폭 a, e 구간 → (a + e)²/3 = 합 구간 위 균등분포 분산.
#   (3) 충돌 핵: g(d) = sqrt(|Σ_c| / |Σ_c + Σ_u|) · exp(−½ dᵀ (Σ_c + Σ_u)⁻¹ d)
#       = E_{x ~ N(d, Σ_u)}[exp(−½ xᵀ Σ_c⁻¹ x)] (정확한 Gaussian 적분). 중심이 겹치고 불확실성이 0 이면 1, 불확실성이 커지면 넓어지고 낮아진다
#       (질량 보존 — 넓어진다고 벌점이 커지지 않는다). 맞닿음(1차원 |d| = a + e)에서 exp(−1.5) = 0.22.
#   (4) 폴리라인 → Gaussian 능선: 점 i 에 Σ_i = s_i² u_i u_iᵀ + σ⊥² n_i n_iᵀ (+ 질의 공분산 Σ_q), s_i = 이웃 점 간격(접선 방향 폭 = 간격 →
#       이웃 Gaussian 이 겹쳐 능선이 매끈, 상대 물결 ≈ exp(−2π²) ≈ 3e-9), u_i = 중앙 차분 접선, n_i = 법선.
#       가중치 ω_i = c · ℓ_i · sqrt(S_nn / (2π det S_i)),  ℓ_i = 점이 대표하는 길이(내부 s_i, 끝점 s_i/2 → Σ ℓ_i = 폴리라인 길이),
#       S_nn = n_iᵀ S_i n_i. 이 정규화로 곧은 선의 능선 높이가 정확히 c 이고 단면은 exp(−h² / (2 S_nn)) (h = 선까지 거리)
#       (선을 따라 적분하면 ∫ exp(−½ rᵀS⁻¹r) dτ = sqrt(2π det S / S_nn) · exp(−h²/(2 S_nn)) — 주변분포).
#       인스턴스별 능선 ρ_m(x) = Σ_{i∈m} ω_i k_i(x), 구조 텐서 J(x) = Σ_i ω_i k_i(x) u_i u_iᵀ (접선 부호 무관).
#   수치: 모두 float32, 2×2 는 닫힌 꼴(역행렬·행렬식). 분모는 아주 작은 값으로만 보호(1e-12) — 값을 바꾸는 자르기 없음.
# 분석: (2026-12-01, 주석만 추가) 학위논문 제6장 §6.2 정의 def:boxgauss(박스→Gaussian), 보조정리 lem:mink(Minkowski 합),
# 분석:   명제 prop:kernel(충돌 핵 g), 정의 def:splat(선택적 splat 점유 P_m 과 재채점 점수 s_m = log σ(z_m) + λ log(1 − P_m)), 명제 prop:occ.
# 분석: 최종 경로에서 쓰이는 것은 '가'(plan_decoder.rescore_splat, nuScenes 평가 전용, σ_v 0.0·λ 1.0 = train 분할 선택값)뿐이다.
# 분석:   '나'(확산 잡음 noise_mode='splat')·'다'(학습 손실 plan_splat_loss)는 최종 config 에서 꺼져 있다(2×2 절제 §9.5 의 대조 칸).
# 분석: 주의: 현재 최종의 splat 재채점은 학생 검출·운동 예측만 쓰고 교사 토큰은 쓰지 않는다(docs/thesis_results_tables_20261201.md §4.2).
import math

import torch

__all__ = ["box_cov", "minkowski_cov", "inv2x2", "traj_yaw", "splat_collision_prob", "polyline_splat",
           "union_prob", "soft_boundary_fraction"]

_EPS = 1e-12


def box_cov(length, width, yaw):
    """균등분포 직사각형의 공분산. length = 지역 x(진행) 길이, width = 지역 y 폭, yaw (라디안). 반환 (..., 2, 2)."""
    c, s = torch.cos(yaw), torch.sin(yaw)
    a = (length * length / 12.0).expand_as(c) if torch.is_tensor(length) else torch.full_like(c, length * length / 12.0)
    b = (width * width / 12.0).expand_as(c) if torch.is_tensor(width) else torch.full_like(c, width * width / 12.0)
    sxx = a * c * c + b * s * s
    syy = a * s * s + b * c * c
    sxy = (a - b) * c * s
    return torch.stack([torch.stack([sxx, sxy], -1), torch.stack([sxy, syy], -1)], -2)


def minkowski_cov(sa, sb):
    """trace 최소 외접 Minkowski 합 공분산 (1 + tB/tA) Σ_A + (1 + tA/tB) Σ_B,  t = sqrt(trace)."""
    ta = (sa[..., 0, 0] + sa[..., 1, 1]).clamp_min(_EPS).sqrt()[..., None, None]
    tb = (sb[..., 0, 0] + sb[..., 1, 1]).clamp_min(_EPS).sqrt()[..., None, None]
    return sa * (1.0 + tb / ta) + sb * (1.0 + ta / tb)


def inv2x2(s):
    """2×2 대칭 양정치 역행렬과 행렬식."""
    a, b, d = s[..., 0, 0], s[..., 0, 1], s[..., 1, 1]
    det = (a * d - b * b).clamp_min(_EPS)
    inv = torch.stack([torch.stack([d, -b], -1), torch.stack([-b, a], -1)], -2) / det[..., None, None]
    return inv, det


def _quad(d, inv):
    """dᵀ inv d. d (..., 2), inv (..., 2, 2)."""
    return (d[..., 0] * (inv[..., 0, 0] * d[..., 0] + inv[..., 0, 1] * d[..., 1])
            + d[..., 1] * (inv[..., 1, 0] * d[..., 0] + inv[..., 1, 1] * d[..., 1]))


def traj_yaw(traj, start_yaw, static_dis_thresh=0.5):
    """SparsePlanDecoder.rescore 의 get_yaw 와 같은 규칙(중앙 차분 접선, 첫 점 = start_yaw, 끝 변위 < static_dis_thresh 면 전부 start_yaw).
    traj (..., T+1, 2) (첫 점 = 현재), start_yaw: traj.shape[:-2] 로 broadcast 가능한 텐서 또는 실수. 반환 (..., T+1)."""
    yaw = traj.new_zeros(traj.shape[:-1])
    yaw[..., 1:-1] = torch.atan2(traj[..., 2:, 1] - traj[..., :-2, 1], traj[..., 2:, 0] - traj[..., :-2, 0])
    yaw[..., -1] = torch.atan2(traj[..., -1, 1] - traj[..., -2, 1], traj[..., -1, 0] - traj[..., -2, 0])
    yaw[..., 0] = start_yaw
    dist = torch.linalg.norm(traj[..., -1, :] - traj[..., 0, :], dim=-1)
    return torch.where((dist < static_dis_thresh)[..., None], yaw[..., :1].expand_as(yaw), yaw)


def union_prob(p, dim):
    """독립 사건 합집합 확률 1 − Π(1 − p_i) (p ∈ [0, 1]). log 합으로 계산."""
    return 1.0 - torch.exp(torch.log1p(-p.clamp(0.0, 1.0 - 1e-6)).sum(dim))


def splat_collision_prob(ego_xy, ego_cov, ag_xy, ag_cov, ag_w, sigma_u=None):
    """선택적 점유 splatting 충돌 확률.
    ego_xy (B, M, T, 2) 자차 박스 중심, ego_cov (B, M, T, 2, 2) 자차 박스 균등 공분산,
    ag_xy (B, A, K, T, 2) 물체 중심(모드 K), ag_cov (B, A, K, T, 2, 2) 물체 박스 균등 공분산,
    ag_w (B, A, K, T) 선택적 가중치(같은 물체의 모드 합 ≤ 1: 확신도 × 모드 확률, 정답이면 유효 마스크),
    sigma_u (T,) 시점별 등방 위치 불확실성 표준편차(m) 또는 None(0).
    반환 P (B, M, T) = 1 − Π_a (1 − Σ_k w_akt · g_akt)  (물체끼리 독립, 같은 물체의 모드는 배타)."""
    sc = minkowski_cov(ego_cov[:, :, None, None], ag_cov[:, None])            # (B, M, A, K, T, 2, 2)
    d = ego_xy[:, :, None, None] - ag_xy[:, None]                              # (B, M, A, K, T, 2)
    if sigma_u is not None:
        var = (sigma_u * sigma_u).to(sc.dtype)                                 # (T,)
        eye = torch.eye(2, dtype=sc.dtype, device=sc.device)
        st = sc + var[:, None, None] * eye
        _, det_c = inv2x2(sc)
        inv_t, det_t = inv2x2(st)
        amp = (det_c / det_t).sqrt()
    else:
        inv_t, _ = inv2x2(sc)
        amp = 1.0
    g = amp * torch.exp(-0.5 * _quad(d, inv_t))                                # (B, M, A, K, T)
    pa = (ag_w[:, None] * g).sum(3).clamp(0.0, 1.0)                            # (B, M, A, T) 물체별(모드 혼합)
    return union_prob(pa, dim=2)                                               # (B, M, T)


def polyline_splat(x, pts, inst_w, sigma_perp, query_cov=None):
    """폴리라인 Gaussian 능선. x (B, K, 2) 질의점, pts (B, M, P, 2) 폴리라인 점, inst_w (B, M) 인스턴스 가중치(0 = 제외),
    sigma_perp 법선 방향 핵 폭(m, ≥ 0), query_cov (B, K, 2, 2) 질의 공분산(자차 footprint 등) 또는 None.
    sigma_perp = 0 이면 query_cov 가 있어야 한다(S 가 양정치).
    반환 rho (B, K, M) 인스턴스별 능선 값(곧은 선 위 = inst_w), J (B, K, 2, 2) 구조 텐서."""
    assert sigma_perp > 0 or query_cov is not None
    seg = pts[:, :, 1:] - pts[:, :, :-1]                                       # (B, M, P-1, 2)
    sl = seg.norm(dim=-1)                                                      # (B, M, P-1)
    zero = sl.new_zeros(sl.shape[:-1] + (1,))
    left, right = torch.cat([zero, sl], -1), torch.cat([sl, zero], -1)         # 점 i 의 왼쪽·오른쪽 선분 길이
    nadj = (left > 0).float() + (right > 0).float()
    sp = (left + right) / nadj.clamp_min(1.0)                                  # 이웃 간격(끝점 = 한쪽)
    ell = 0.5 * (left + right)                                                 # 대표 길이(Σ = 폴리라인 길이)
    tg = torch.cat([seg[:, :, :1], pts[:, :, 2:] - pts[:, :, :-2], seg[:, :, -1:]], 2)   # 중앙 차분(끝점 한쪽)
    u = tg / tg.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    n = torch.stack([-u[..., 1], u[..., 0]], -1)
    spc = sp.clamp_min(1e-3)
    S = (spc * spc)[..., None, None] * (u[..., :, None] * u[..., None, :]) \
        + (sigma_perp * sigma_perp) * (n[..., :, None] * n[..., None, :])      # (B, M, P, 2, 2)
    B, K = x.shape[:2]
    S = S[:, None]                                                             # (B, 1, M, P, 2, 2)
    if query_cov is not None:
        S = S + query_cov[:, :, None, None]                                    # (B, K, M, P, 2, 2)
    inv, det = inv2x2(S)
    nb = n[:, None]
    snn = _quad(nb, S)                                                         # nᵀ S n
    w = (inst_w[..., None] * ell)[:, None] * (snn / (2.0 * math.pi * det)).sqrt()   # (B, K|1, M, P)
    r = x[:, :, None, None] - pts[:, None]                                     # (B, K, M, P, 2)
    k = torch.exp(-0.5 * _quad(r, inv))
    wk = w * k                                                                 # (B, K, M, P)
    rho = wk.sum(-1)                                                           # (B, K, M)
    uu = (u[..., :, None] * u[..., None, :])[:, None]                          # (B, 1, M, P, 2, 2)
    J = (wk[..., None, None] * uu).sum((2, 3))                                 # (B, K, 2, 2)
    return rho, J


def soft_boundary_fraction(s_hit, delta0, conf, sigma, n_quad=32):
    """경계 Gaussian 단면을 따라 잡음 변위를 부드럽게 줄이는 비율(투과율 적분).
    변위 ray y(s) = m + s·d (s ∈ [0, 1]) 가 경계 r 을 s_r (> 0) 에서 가로지르고, 평균점 m 에서 그 경계선까지 거리가 δ0_r 이면
    ray 위 경계까지 남은 거리 δ_r(s) = δ0_r (1 − s/s_r). 경계 Gaussian 단면 N(0, σ²) 의 "평균점 쪽 절반" 을 지나간 비율
      q_r(s) = clamp((Φ(−δ_r(s)/σ) − Φ(−δ0_r/σ)) / (½ − Φ(−δ0_r/σ)), 0, 1)   (s ≥ s_r 이면 1 — 경계선에서 정확히 다 지남)
    투과율 T(s) = Π_r (1 − c_r q_r(s)) (3DGS 의 알파 합성 투과율과 같은 꼴, c_r = 경계 확신도). 남길 변위 비율 = ∫_0^1 T(s) ds 를
    오른쪽 Riemann 합 (1/Q) Σ_{q=1..Q} T(q/Q) 로 계산(T 가 감소함수라 적분 이하 → c = 1 이면 경계를 넘지 않음이 보장된다).
    s_hit, delta0, conf: (..., R) (경계 없으면 conf = 0). 반환 (f_int (...), T1 = T(1) (...))."""
    sq = torch.arange(1, n_quad + 1, dtype=s_hit.dtype, device=s_hit.device) / n_quad   # (Q,)
    s_r = s_hit.clamp_min(1e-9)[..., None]                                     # (..., R, 1)
    d0 = delta0.clamp_min(0.0)[..., None]
    dl = (d0 * (1.0 - sq / s_r)).clamp_min(0.0)                                # (..., R, Q)
    nd = torch.distributions.Normal(torch.zeros((), dtype=s_hit.dtype, device=s_hit.device),
                                    torch.ones((), dtype=s_hit.dtype, device=s_hit.device))
    phi0 = nd.cdf(-d0 / sigma)
    den = (0.5 - phi0)
    q = torch.where(den > 1e-12, (nd.cdf(-dl / sigma) - phi0) / den.clamp_min(1e-12), torch.ones_like(dl))
    q = torch.where(sq >= s_r, torch.ones_like(q), q.clamp(0.0, 1.0))
    T = (1.0 - conf[..., None] * q).prod(-2)                                   # (..., Q)
    return T.mean(-1), T[..., -1]
