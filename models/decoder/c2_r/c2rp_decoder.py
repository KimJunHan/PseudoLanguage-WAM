# 수정(2026-12-03 19시대): 사용자 지시 "C2-R 에서 Gaussian splatting 과 MeanFlow 방법을 계획기의 미래 주행궤적 개선에도 추가하자" — 새 파일.
#   C2-R(c2r_decoder.py, 1 단계 선별 사전 등록 해시 고정 → 그 파일은 고치지 않는다)을 상속해 2 단계(계획) 경로만 더한다.
#   설계·사전 등록 docs/c2_rp_prereg_20261203.md.
#   (a) 계획 질의도 같은 장면 키 K = conv([S_t, Ŝ_fut]) 를 읽는다: plan_anchor_encoder 출력(계획 질의 위치 임베딩)에
#       MLP([K 를 후보 궤적 6 시점 위치에서 표본한 평균·최대, (후보 − τ̂)/10]) 을 더한다(마지막 층 0 초기화 → 시작 = 기준과 같은 출력).
#       det/map 과 같은 주입 자리(앵커 인코더 출력)라 operation_order 는 바꾸지 않는다(deformable 계획 층과 같은 '위치 표본' 방식).
#   (b) MeanFlow 자차 궤적: 조건 = [K 전역 평균·최대 풀링, 명령 one-hot, ego_status] → 1 스텝 생성 τ̂(6 시점 누적, lidar m; ε = 0, 결정적).
#       학습 = MeanFlow JVP 손실(표적 = GT 누적 궤적, DiffusionDrive 정규화 x:(x+1)/13, y:(y−27)/29; 6 시점 마스크 완비 표본만).
#       τ̂ 는 (a) 의 후보별 편차 입력으로 계획 질의에 들어가는 사전(prior)이다(후보 집합에 끼우지 않는다 — 점수 척도가 없어서).
#   (c) 미래 점유 재채점(C2-SG 방식): 평가(eval)에서만 마지막 층 계획 점수를 z' = logit(σ(z)·(1 − P)^λ) 로 바꾼다.
#       P = max_k Ŝ_k(후보 궤적의 t_k 위치), t_k = 0.5/1/2 s(시점 색인 0/1/3), Ŝ = MeanFlow 미래 물체 점유. λ = 1 고정(배포 splat λ 와 같은 값,
#       선택 없음). 그 뒤 기존 plan_decoder rescore(splat)가 그대로 이어진다. 학습 중에는 점수를 바꾸지 않는다.
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from mmdet.models import HEADS

from .c2r_decoder import SparseOneDecoderDNC2R, _sample, _temb, NB

__all__ = ["SparseOneDecoderDNC2RP"]

T_FUT = 6
NORM_OFF = (-1.0, 27.0)
NORM_SCL = (13.0, 29.0)


class _MFE(nn.Module):
    """u(z, r, t | c): z = 정규화 자차 누적 궤적 12 차원."""
    def __init__(s, c_dim, w=256):
        super().__init__()
        s.c = nn.Sequential(nn.Linear(c_dim, w), nn.SiLU(), nn.Linear(w, w))
        s.net = nn.Sequential(nn.Linear(T_FUT * 2 + 128 + w, w), nn.SiLU(), nn.Linear(w, w), nn.SiLU(),
                              nn.Linear(w, w), nn.SiLU(), nn.Linear(w, T_FUT * 2))
        nn.init.zeros_(s.net[-1].weight); nn.init.zeros_(s.net[-1].bias)

    def forward(s, z, r, t, c):
        return s.net(torch.cat([z, _temb(r), _temb(t - r), s.c(c)], -1))


@HEADS.register_module()
class SparseOneDecoderDNC2RP(SparseOneDecoderDNC2R):
    def __init__(self, c2rp=None, **kwargs):
        super().__init__(**kwargs)
        cfg = dict(c2rp or {})
        unknown = set(cfg) - {"w_mfe", "lam_occ", "ego_status_dim"}
        if unknown:
            raise ValueError(f"c2rp 알 수 없는 키 {sorted(unknown)}")
        if "plan" not in self.query_select:
            raise ValueError("C2-RP: plan 쿼리 필요(2 단계 전용)")
        self.w_mfe = float(cfg.get("w_mfe", 1.0))
        self.lam_occ = float(cfg.get("lam_occ", 1.0))
        self.es_dim = int(cfg.get("ego_status_dim", 10))
        self.mfe = _MFE(128 + 3 + self.es_dim)
        self.k_plan = nn.Sequential(nn.Linear(128 + T_FUT * 2, 256), nn.ReLU(inplace=True), nn.Linear(256, 256))
        nn.init.zeros_(self.k_plan[-1].weight); nn.init.zeros_(self.k_plan[-1].bias)
        self.register_buffer("n_off", torch.tensor(NORM_OFF), persistent=False)
        self.register_buffer("n_scl", torch.tensor(NORM_SCL), persistent=False)
        self._kin = None; self._metas = None; self._tau = None
        self.k_conv.register_forward_pre_hook(self._cap_kin)
        self.plan_anchor_encoder.register_forward_hook(self._hook_plan)

    def _cap_kin(self, module, inputs):
        self._kin = inputs[0]                                   # [S (1+CF), Ŝ (3)] — Ŝ 는 마지막 3 채널

    def _cond(self, key):
        m = self._metas
        cmd = m["gt_ego_fut_cmd"].float()
        es = m["ego_status"].float().reshape(key.shape[0], -1)
        if es.shape[1] != self.es_dim:
            raise RuntimeError(f"C2-RP: ego_status 차원 {es.shape[1]} != {self.es_dim}")
        return torch.cat([key.mean((2, 3)), key.amax((2, 3)), cmd, es], 1)

    def _ego_mf(self, key):
        """τ̂ (B, 6, 2) 누적 m. 학습이면 MeanFlow 손실도 self._c2r_loss 에 넣는다."""
        with torch.autocast("cuda", enabled=False):
            key = key.float(); c = self._cond(key); B = key.shape[0]
            zero = torch.zeros(B, device=key.device); one = torch.ones(B, device=key.device)
            x_hat = -self.mfe(torch.zeros(B, T_FUT * 2, device=key.device), zero, one, c)
            tau = (x_hat.reshape(B, T_FUT, 2) * self.n_scl + self.n_off)
            if self.training:
                m = self._metas
                gt = m["gt_ego_fut_trajs_2hz"].float().cumsum(1)
                ok = (m["gt_ego_fut_masks_2hz"].float().reshape(B, -1)[:, :T_FUT] > 0).all(1).float()
                x0 = ((gt - self.n_off) / self.n_scl).reshape(B, -1); x1 = torch.randn_like(x0)
                t = torch.rand(B, device=key.device); r = torch.rand(B, device=key.device)
                t, r = torch.maximum(t, r), torch.minimum(t, r)
                r = torch.where(torch.rand(B, device=key.device) < 0.75, t, r)
                z = (1 - t)[:, None] * x0 + t[:, None] * x1
                vel = x1 - x0
                u, dudt = torch.func.jvp(lambda z_, r_, t_: self.mfe(z_, r_, t_, c), (z, r, t),
                                         (vel, torch.zeros_like(r), torch.ones_like(t)))
                tgt = (vel - (t - r)[:, None] * dudt).detach()
                err = ((u - tgt) ** 2).mean(1)
                wgt = ok / (err.detach() + 1e-3) ** 0.5
                loss = self.w_mfe * (wgt * err).sum() / ok.sum().clamp_min(1.0)
                if not torch.isfinite(loss):
                    raise RuntimeError("C2-RP 비유한 손실 c2r_loss_mfe")   # 건너뛰지 않는다
                self._c2r_loss["c2r_loss_mfe"] = loss
        return tau

    def _hook_plan(self, module, inputs, output):
        if self._key is None:
            return output
        if self._tau is None:
            self._tau = self._ego_mf(self._key)
        anc = inputs[0].detach().float(); B, Q = anc.shape[:2]
        pts = anc.reshape(B, Q, T_FUT, 2)
        k = _sample(self._key.float(), pts.reshape(B, Q * T_FUT, 2)).reshape(B, Q, T_FUT, -1)
        dev = ((pts - self._tau[:, None]) / 10.0).reshape(B, Q, -1)
        add = self.k_plan(torch.cat([k.mean(2), k.amax(2), dev], -1))
        if isinstance(output, tuple):
            return (output[0] + add.to(output[0].dtype),) + tuple(output[1:])
        return output + add.to(output.dtype)

    def forward(self, img, feature_maps, metas):
        self._metas = metas; self._tau = None; self._kin = None
        try:
            outs = super().forward(img, feature_maps, metas)
            if self._tau is None:
                raise RuntimeError("C2-RP: 계획 앵커 인코더 훅이 불리지 않았다")
            if not self.training and self.lam_occ > 0:
                self._rescore_occ(outs[3])
            return outs
        finally:
            self._metas = None; self._tau = None; self._kin = None

    @torch.no_grad()
    def _rescore_occ(self, plan_output):
        sh = self._kin[:, -3:].float()                          # (B, 3, NB, NB) 0.5/1/2 s 미래 점유 ∈ [0, 1]
        z = plan_output["classification"][-1]; reg = plan_output["prediction"][-1]
        B, _, Q = z.shape
        pos = reg.float().cumsum(-2).reshape(B, Q, T_FUT, 2)
        P = torch.zeros(B, Q, device=z.device)
        for ch, ti in enumerate((0, 1, 3)):
            P = torch.maximum(P, _sample(sh[:, ch:ch + 1], pos[:, :, ti])[..., 0])
        P = P.clamp(0.0, 0.999)
        lp = Fn.logsigmoid(z.float()[:, 0]) + self.lam_occ * torch.log1p(-P)     # log σ(z') = log σ(z) + λ log(1 − P)
        z_new = lp - torch.log((-torch.expm1(lp)).clamp_min(1e-12))               # z' = logit(exp(lp))  # 수정(12-05 추가 등록 2): 부호를 clamp 안으로 — 기존은 log(-1e-12)=NaN
        plan_output["classification"][-1] = z_new[:, None].to(z.dtype)
