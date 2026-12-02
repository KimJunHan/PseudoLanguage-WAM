# 수정(2026-11-28): 사용자 결정(11-28) "언어 조건 Gaussian(language-conditioned Gaussians)" — 새 파일(기존 소스 변경 없음).
#   설계·사전 등록 관문: docs/lang_cond_gaussian_20261128.md.
#   물체 평균 μ 는 학생 자신의 모션 예측 그대로(지연 없음, 교사 기하 정확도 불필요). 언어 융합 질의(교사 토큰 gated cross-attn 뒤 학생 질의)가
#   물체별 위치 불확실성 공분산 Σ_u,a(t) 와 위험 가중치 w_a 를 예측하고, 기존 splat rescore(models/common/gaussian_splat.py 식 (3))에 넣는다.
#
#   (1) 공분산(안전한 매개변수화 — 항상 양정치):
#       s_∥,a(t) = s_min + softplus(u_∥0,a) + softplus(u_∥1,a)·τ_t,  s_⊥,a(t) = s_min + softplus(u_⊥0,a) + softplus(u_⊥1,a)·τ_t
#       (τ_t = t·Δt 초, s_min = 0.05 m), Σ_u,akt = R(ψ_akt) diag(s_∥², s_⊥²) R(ψ_akt)ᵀ, ψ_akt = 모션 모드 k 의 시점 t 진행 방위(traj_yaw 규칙,
#       rescore_splat 의 박스 방위와 같은 값). "끼어들 수 있다/건널 수 있다" = s_∥ 를 키워 진행 방향으로 부풀림.
#   (2) 가중치: w_akt = σ(logit(c_a) + δ_a) · p_ak  (c_a 검출 확신도, p_ak 정규화 모션 모드 점수 — δ_a = 0 이면 rescore_splat 의 w 와 같다).
#   (3) 충돌 핵: g = sqrt(|Σ_c| / |Σ_c + Σ_u,akt|) exp(−½ dᵀ (Σ_c + Σ_u,akt)⁻¹ d) — splat_collision_prob 의 등방 Σ_u = σ_u(t)² I 를
#       물체·모드·시점별 비등방 Σ_u,akt 로 일반화(질량 보존 그대로). Σ_u,akt = σ_u(t)² I 를 넣으면 splat_collision_prob 와 비트 단위 같다
#       (같은 연산 순서; tools/lang_cond_gaussian/smoke_cpu.py 검사 1).
#   (4) 학습 신호(계획 손실 아님 — 11-16 loss_plan_splat 실패 반복 금지): 정답과 짝지은 물체의 미래 위치 y_at 에 대한
#       모드 혼합 음의 로그 우도 NLL = −log Σ_k p_ak N(y_at; μ_akt, Σ_u,akt) (모드 점수 p 는 고정 — 불확실성 보정만 배운다) +
#       존재 보정 BCE(σ(logit c_a + δ_a), 1[정답 짝 있음]).
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .gaussian_splat import inv2x2, _quad, union_prob, minkowski_cov, box_cov, traj_yaw

__all__ = ["S_MIN", "cond_cov", "scales_from_raw", "splat_collision_prob_cov", "rescore_splat_cond", "mixture_nll",
           "LangCondGaussHead", "inv_softplus"]

S_MIN = 0.05  # m — 공분산 하한(양정치 보장, 결과를 자르지 않는다: softplus 출력에 더하는 상수)


def inv_softplus(y):
    """softplus 의 역함수(y > 0). 머리 출력 초기값을 전역 맞춤 값에 맞출 때."""
    y = torch.as_tensor(y, dtype=torch.float32)
    return y + torch.log(-torch.expm1(-y))


def scales_from_raw(raw, tau):
    """raw (..., 4) = (u_∥0, u_∥1, u_⊥0, u_⊥1), tau (T,) 초. 반환 s_∥, s_⊥ (..., T) (m, ≥ S_MIN)."""
    sp = F.softplus(raw)
    s_par = S_MIN + sp[..., 0:1] + sp[..., 1:2] * tau
    s_perp = S_MIN + sp[..., 2:3] + sp[..., 3:4] * tau
    return s_par, s_perp


def cond_cov(s_par, s_perp, yaw):
    """Σ = R(ψ) diag(s_∥², s_⊥²) R(ψ)ᵀ. s_par·s_perp·yaw 같은 모양(broadcast). 반환 (..., 2, 2)."""
    return _rot_diag(s_par * s_par, s_perp * s_perp, yaw)


def _rot_diag(a, b, yaw):
    c, s = torch.cos(yaw), torch.sin(yaw)
    a, b = torch.broadcast_tensors(a, b)
    a, c = torch.broadcast_tensors(a, c)
    b, s = torch.broadcast_tensors(b, s)
    sxx = a * c * c + b * s * s
    syy = a * s * s + b * c * c
    sxy = (a - b) * c * s
    return torch.stack([torch.stack([sxx, sxy], -1), torch.stack([sxy, syy], -1)], -2)


def splat_collision_prob_cov(ego_xy, ego_cov, ag_xy, ag_cov, ag_w, ag_cov_u=None):
    """splat_collision_prob 와 같은 입력·반환, 위치 불확실성만 물체·모드·시점별 공분산 ag_cov_u (B, A, K, T, 2, 2) 또는 None(0).
    연산 순서는 splat_collision_prob 와 같다(ag_cov_u = σ_u(t)² I 이면 비트 단위 같은 값)."""
    sc = minkowski_cov(ego_cov[:, :, None, None], ag_cov[:, None])            # (B, M, A, K, T, 2, 2)
    d = ego_xy[:, :, None, None] - ag_xy[:, None]                              # (B, M, A, K, T, 2)
    if ag_cov_u is not None:
        st = sc + ag_cov_u[:, None].to(sc.dtype)
        _, det_c = inv2x2(sc)
        inv_t, det_t = inv2x2(st)
        amp = (det_c / det_t).sqrt()
    else:
        inv_t, _ = inv2x2(sc)
        amp = 1.0
    g = amp * torch.exp(-0.5 * _quad(d, inv_t))                                # (B, M, A, K, T)
    pa = (ag_w[:, None] * g).sum(3).clamp(0.0, 1.0)                            # (B, M, A, T)
    return union_prob(pa, dim=2)                                               # (B, M, T)


def rescore_splat_cond(pd, plan_cls, plan_reg, motion_cls, motion_reg, det_anchors, det_confidence, penalty,
                       sigma_v=None, raw_scale=None, w_delta=None, score_thresh=0.15, static_dis_thresh=0.5, dim_scale=1.1):
    """SparsePlanDecoder.rescore_splat 의 일반화(pd = SparsePlanDecoder 인스턴스, 자차 크기·오프셋·앵커 주기를 읽기만 한다).
    raw_scale (bs, A, 4) 이면 물체별 비등방 Σ_u(식 (1)), None 이면 종전 등방 σ_v 규칙(sigma_v 필요).
    w_delta (bs, A) 이면 w = σ(logit c + δ)·p, None 이면 종전 w = c·p.
    raw_scale = w_delta = None 이면 pd.rescore_splat(..., sigma_v, penalty) 와 비트 단위 같은 점수(smoke_cpu.py 검사 2).
    반환 (점수 (bs, M), P_m (bs, M))."""
    plan_cls, plan_reg, motion_cls, motion_reg = plan_cls.float(), plan_reg.float(), motion_cls.float(), motion_reg.float()
    det_anchors, det_confidence = det_anchors.float(), det_confidence.float()
    from .box3d import W, L, SIN_YAW, COS_YAW
    bs, M, T, _ = plan_reg.shape
    hz = float(str(pd.anchor_refer[1]).lower().replace("hz", ""))
    dt = 1.0 / hz
    zeros = plan_reg.new_zeros(bs, M, 1, 2)
    ego_cat = torch.cat([zeros, plan_reg], dim=-2)
    ego_yaw = traj_yaw(ego_cat, pd.ego_start_yaw, static_dis_thresh)[..., 1:]
    off = pd.rescore_ego_offset
    ego_xy = plan_reg + off * torch.stack([torch.cos(ego_yaw), torch.sin(ego_yaw)], -1)
    ego_cov = box_cov(pd.ego_size[0] * dim_scale, pd.ego_size[1] * dim_scale, ego_yaw)

    mreg = motion_reg[..., :T, :]
    mcat = torch.cat([mreg.new_zeros(mreg.shape[:-2] + (1, 2)), mreg], dim=-2) + det_anchors[:, :, None, None, :2]
    box_yaw = torch.atan2(det_anchors[..., SIN_YAW], det_anchors[..., COS_YAW])
    ag_yaw = traj_yaw(mcat, box_yaw[..., None], static_dis_thresh)[..., 1:]              # (bs, A, K, T)
    dims = det_anchors[..., [W, L]].clamp(max=5.0).exp()
    ag_cov = box_cov(dims[..., 0, None, None], dims[..., 1, None, None], ag_yaw)
    valid = (det_confidence >= score_thresh).to(plan_reg.dtype)
    p = motion_cls / motion_cls.sum(-1, keepdim=True).clamp_min(1e-12)
    if w_delta is None:
        c = det_confidence
    else:
        c = torch.sigmoid(torch.logit(det_confidence.clamp(1e-6, 1 - 1e-6)) + w_delta.float())
    w = (c * valid)[..., None] * p
    w = w[..., None].expand(-1, -1, -1, T)
    tsteps = torch.arange(1, T + 1, dtype=plan_reg.dtype, device=plan_reg.device)
    if raw_scale is None:
        if sigma_v is None:
            raise ValueError("raw_scale 이 없으면 sigma_v 가 필요하다")
        sig = float(sigma_v) * dt * tsteps
        var = sig * sig
        eye = torch.eye(2, dtype=plan_reg.dtype, device=plan_reg.device)
        cov_u = (var[:, None, None] * eye).expand(bs, mcat.shape[1], mcat.shape[2], T, 2, 2)
    else:
        s_par, s_perp = scales_from_raw(raw_scale.float(), dt * tsteps)             # (bs, A, T)
        cov_u = cond_cov(s_par[:, :, None], s_perp[:, :, None], ag_yaw)            # (bs, A, K, T, 2, 2)
    P = splat_collision_prob_cov(ego_xy, ego_cov, mcat[..., 1:, :], ag_cov, w, cov_u)
    Pm = P.max(-1).values
    score = F.logsigmoid(plan_cls) + float(penalty) * torch.log((1.0 - Pm).clamp_min(1e-6))
    return score, Pm


def mixture_nll(y, ymask, mu, p, s_par, s_perp, yaw):
    """모드 혼합 2D Gaussian 음의 로그 우도(점 단위 평균).
    y (N, T, 2) 정답 미래 위치, ymask (N, T) 유효, mu (N, K, T, 2) 모드 평균, p (N, K) 모드 확률(합 1, 고정),
    s_par·s_perp (N, T) 또는 (N, K, T), yaw (N, K, T). 반환 (평균 NLL 스칼라, 점별 NLL (N, T))."""
    if s_par.dim() == 2:
        s_par, s_perp = s_par[:, None], s_perp[:, None]
    cov = cond_cov(s_par, s_perp, yaw)                                         # (N, K, T, 2, 2)
    inv, det = inv2x2(cov)
    d = y[:, None] - mu                                                        # (N, K, T, 2)
    logn = -0.5 * _quad(d, inv) - 0.5 * torch.log(det) - math.log(2 * math.pi)  # (N, K, T)
    lp = torch.logsumexp(torch.log(p.clamp_min(1e-12))[..., None] + logn, dim=1)  # (N, T)
    nll = -lp
    m = ymask.to(nll.dtype)
    return (nll * m).sum() / m.sum().clamp_min(1.0), nll


class LangCondGaussHead(nn.Module):
    """물체 질의 → (u_∥0, u_∥1, u_⊥0, u_⊥1, δ). 입력 = [LN(f_a), LN(r_a)] (언어 갈래 r = 교사 토큰 교차 어텐션 판독,
    가림 갈래 r = 교사 토큰 0 의 판독 — 같은 구조·같은 매개변수 수). use_r=False 면 f_a 만(점검용).
    마지막 층 가중치 0 초기화 + bias = 전역 맞춤 값 → 학습 시작점 = 전역(특징 무관) Σ·w."""

    def __init__(self, dim_f=256, dim_r=256, hidden=128, use_r=True, init_raw=None, init_delta=0.0):
        super().__init__()
        self.use_r = bool(use_r)
        din = dim_f + (dim_r if self.use_r else 0)
        self.ln_f = nn.LayerNorm(dim_f)
        self.ln_r = nn.LayerNorm(dim_r) if self.use_r else None
        self.mlp = nn.Sequential(nn.Linear(din, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU())
        self.out = nn.Linear(hidden, 5)
        nn.init.zeros_(self.out.weight)
        b = torch.zeros(5)
        if init_raw is not None:
            b[:4] = torch.as_tensor(init_raw, dtype=torch.float32)
        b[4] = float(init_delta)
        with torch.no_grad():
            self.out.bias.copy_(b)

    def forward(self, f, r=None):
        x = self.ln_f(f.float())
        if self.use_r:
            x = torch.cat([x, self.ln_r(r.float())], -1)
        o = self.out(self.mlp(x))
        return o[..., :4], o[..., 4]
