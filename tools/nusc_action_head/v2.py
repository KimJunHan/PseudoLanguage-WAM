# 신규(2026-12-02): 행동 토큰 주행 머리 v2 — 표현(교사 어휘 토큰 + 조각별 연속 보정)·복호·잔차 목표·머리. 설계 docs/action_head_v2_20261202.md.
"""v2 표현 (세 데이터셋 같음)
  토큰 tok_t ∈ 교사 Action 코드북(K), 0.5 s 조각, 조각 시작 자세 기준 (Δx, Δy, Δθ) — v1 과 같은 어휘·같은 정답 토큰(교사 SFT 라벨 알고리즘).
  복호 = forward_stop 코드북(|Δxy| < 0.01 m 인 '정지' 토큰의 국소 변위를 같은 크기의 국소 전방으로; Δθ 그대로 — coll_floor 진단의 근본 원인 수정)
         + 조각별 연속 보정 ρ_t (조각 국소 좌표 2-d, |ρ| ≤ RHO_MAX 성분별, 정지 토큰에서는 0 고정 → 정지 구간 접선 yaw 흔들림 재발 방지).
  위치 누적: p_t = p_{t-1} + R(θ_{t-1})·(book_fs[tok_t].xy + ρ_t),  θ_t = θ_{t-1} + book[tok_t].θ.
  보정 목표(정답 토큰 기준, teacher forcing): ρ*_t = R(−θ_{t-1})(gt_t − gt_{t-1}) − book_fs[tok_t].xy, 정지 토큰은 0, 성분별 ±RHO_MAX 자름.
"""
import numpy as np

EPS_STOP = 0.01
RHO_MAX = 0.1


def fs_book(book, eps=EPS_STOP):
    b = np.asarray(book, np.float64).copy(); n = np.linalg.norm(b[:, :2], axis=1); m = n < eps
    b[m, 0] = 0.0; b[m, 1] = n[m]
    return b, m


def decode_v2(book, toks, rho=None):
    """book = 원 코드북 (K,3). toks (n,T), rho (n,T,2) 또는 None → (n,T,2)."""
    fb, stop = fs_book(book)
    toks = np.asarray(toks); N, T = toks.shape
    pos = np.zeros((N, 2)); th = np.zeros(N); out = np.zeros((N, T, 2))
    for t in range(T):
        b = fb[toks[:, t]]; d = b[:, :2].copy()
        if rho is not None:
            d = d + np.where(stop[toks[:, t]][:, None], 0.0, np.clip(rho[:, t], -RHO_MAX, RHO_MAX))
        c, s = np.cos(th), np.sin(th)
        pos = pos + np.stack([c * d[:, 0] - s * d[:, 1], s * d[:, 0] + c * d[:, 1]], -1)
        th = th + b[:, 2]
        out[:, t] = pos
    return out


def rho_target(book, toks, gt):
    """정답 토큰 toks (n,T), gt (n,T,2) → ρ* (n,T,2) (정지 토큰 0, 성분별 자름)."""
    fb, stop = fs_book(book)
    toks = np.asarray(toks); N, T = toks.shape
    prev = np.zeros((N, 2)); th = np.zeros(N); out = np.zeros((N, T, 2))
    for t in range(T):
        d = gt[:, t] - prev
        c, s = np.cos(-th), np.sin(-th)
        loc = np.stack([c * d[:, 0] - s * d[:, 1], s * d[:, 0] + c * d[:, 1]], -1)
        r = loc - fb[toks[:, t], :2]
        r[stop[toks[:, t]]] = 0.0
        out[:, t] = np.clip(r, -RHO_MAX, RHO_MAX)
        prev = gt[:, t]; th = th + fb[toks[:, t], 2]
    return out


def build_model_v2(arm, d0, K, T, n_teacher, d_t=256, d=256):
    """v1 common.build_model 과 같은 몸통 + 단계별 보정 출력 ρ = RHO_MAX·tanh(Linear(h)) (2-d)."""
    import torch
    import torch.nn as nn
    import common as C
    base = C.build_model(arm, d0, K, T, n_teacher, d_t=d_t, d=d)

    class V2(nn.Module):
        def __init__(self):
            super().__init__()
            self.b = base
            self.use_t = base.use_t
            self.rho = nn.Linear(d, 2)
            nn.init.zeros_(self.rho.weight); nn.init.zeros_(self.rho.bias)

        @property
        def gate(self):
            return self.b.gate

        def forward(self, x0, q, t=None):
            b = self.b
            m = b.enc(b.inp(torch.cat([x0, b.qn(q)], -1)))
            h = b.dec(b.sq.unsqueeze(0).expand(m.shape[0], -1, -1), m)
            if b.use_t:
                kv = b.tp(b.tn(t)) + b.tpos
                a, _ = b.xa(b.xn(h), kv, kv, need_weights=False)
                h = h + torch.tanh(b.gate) * a
            h = h + b.ff(b.fn(h))
            hn = b.on(h)
            return b.cls(hn), RHO_MAX * torch.tanh(self.rho(hn))
    return V2()
