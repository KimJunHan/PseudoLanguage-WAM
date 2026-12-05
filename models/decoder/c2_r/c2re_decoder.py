# 수정(2026-12-03 19시대): 사용자 지시 "Gaussian 과 MeanFlow diffusion 의 신뢰도를 높이기 위해 EntON(Jäger & Jutzi, arXiv 2603.06216)
#   방식을 Diffusion 까지 확장해 학생 모델의 인지·계획을 개선" — C2-R+E. 새 파일(C2-R·C2-RP 파일 무수정, 상속).
#   설계·사전 등록 docs/c2_re_prereg_20261203.md.
#   EntON 핵심: Gaussian 중심의 이웃 공분산 C → 정규화 고유값 λ'_i = λ_i / Σλ → Eigenentropy E = −Σ λ'_i ln λ'_i ∈ [0, ln 3].
#     낮은 E(선형·평면, 질서) → 분할(조밀화), 높은 E(등방, 무질서) → 가지치기.
#   피드포워드 판으로 옮긴 것(장면별 최적화 없음):
#   (1) Gaussian 장면 — 패치 Gaussian 점(깊이 상위 4 칸 3 차원 점, 가중 = 불투명도 × 깊이 확률, stop-grad)의 가중 1·2 차 모멘트를
#       BEV 칸(0.8 m)에 모으고 3×3 칸(2.4 m) 이웃으로 합쳐 칸별 3×3 공분산 → E, 주고유벡터 ε1.
#       (EntON 의 kNN 대신 고정 반경 이웃: 표본당 약 1.7 만 점 × 배치 16 의 kNN 은 메모리 한도 밖 — 사전 등록에 적은 차이.)
#       · 가지치기: 점 불투명도 × (1 − σ((E − 1.0)/0.03))   (E > 1.0 ≈ 0.91·ln 3 = 무질서 = 깊이 잡음으로 보고 줄임)
#       · 분할: m = σ((ln 2 − E)/0.03) 만큼 점을 ε1(수평 성분) 방향 ±0.5·√λ1 위치의 두 자식(각 불투명도 m/2, 크기 /1.6, 3DGS 분할 규칙)으로 나눔.
#       교사 경로: 점 깊이 분포는 교사 기하 BEV 점유 사전(C2-R g_tprior)을 받으므로 E 는 교사 사전으로 놓인 Gaussian 위에서 계산된다.
#   (2) MeanFlow 확장 — E 를 미래 점유 생성의 신뢰도·구조로 쓴다.
#       · 조건에 [E/ln3·유효, 유효, cos2θ, sin2θ](θ = ε1 방위, 부호 모호성 때문에 2 배각) 4 채널 추가.
#       · 순방향 잡음 칸별 크기 s(E) = clamp(√(E/ln3), 0.3, 1)(유효 칸만, 나머지 1): 질서 있는 구조에서 작은 잡음(선택적 잡음).
#       · 미래 점유 MeanFlow 손실 칸별 가중 w = 1 + 유효·(1 − E/ln3).
#       · 장면 키 K 에 k_e([E 채널 4]) 를 더한다(0 초기화) → det·map(그리고 C2-RPE 에서 계획) 질의가 구조 신뢰도를 읽는다.
#   (3) 계획(C2-RPE): C2-RP 의 미래 점유 재채점 P 에 신뢰도 (0.5 + 0.5·(1 − E/ln3)) 를 곱한다(유효 칸만, 나머지 1).
#       C3(선택적 Gaussian 잡음 확산 계획) 재설계 C3-E 는 같은 E·ε1 지도로 잡음 방향·크기를 정한다 — 다음 단계(문서 §5).
import json
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from mmdet.models import HEADS

from ..denoising.decoder_dn import SparseOneDecoderDN
from .c2r_decoder import SparseOneDecoderDNC2R, _MF, _sample, _soft_iou_err, CF, D_BINS, NB, RES, TOPK, X0
from .c2rp_decoder import SparseOneDecoderDNC2RP

__all__ = ["SparseOneDecoderDNC2RE", "SparseOneDecoderDNC2RPE"]

LN2, LN3 = math.log(2.0), math.log(3.0)
NE = 4                                                    # E 조건 채널 수


class _MFE4(_MF):
    """C2-R _MF 와 같고 조건 채널만 NE 개 더 받는다."""
    def __init__(s, w=64, nb=4):
        super().__init__(w, nb)
        s.inp = nn.Conv2d(3 + 1 + CF + NE, w, 3, stride=2, padding=1)


@HEADS.register_module()
class SparseOneDecoderDNC2RE(SparseOneDecoderDNC2R):
    def __init__(self, c2re=None, **kwargs):
        super().__init__(**kwargs)
        cfg = dict(c2re or {})
        unknown = set(cfg) - {"tau_prune", "tau_split", "temp", "on"}
        if unknown:
            raise ValueError(f"c2re 알 수 없는 키 {sorted(unknown)}")
        self.e_tau_p = float(cfg.get("tau_prune", 1.0))
        self.e_tau_s = float(cfg.get("tau_split", LN2))
        self.e_temp = float(cfg.get("temp", 0.03))
        self.mf = _MFE4()
        self.k_e = nn.Sequential(nn.Conv2d(NE, 32, 3, padding=1), nn.SiLU(), nn.Conv2d(32, 64, 3, padding=1))
        nn.init.zeros_(self.k_e[-1].weight); nn.init.zeros_(self.k_e[-1].bias)
        self._emap = None

    # ---------- EntON: 칸별 Eigenentropy
    @torch.no_grad()
    def _eigenentropy(self, xyz, a):
        """xyz (B,M,3), a (B,M) → E (B,NB*NB), 유효 (B,NB*NB), ε1 수평 (B,NB*NB,2), λ1 (B,NB*NB)."""
        B, M, _ = xyz.shape
        c = torch.floor((xyz[..., :2] - X0) / RES).long()
        ok = ((c >= 0) & (c < NB)).all(-1)
        idx = (c[..., 1].clamp(0, NB - 1) * NB + c[..., 0].clamp(0, NB - 1))
        a = a * ok
        p = xyz.double(); a = a.double()
        mom = torch.cat([a[..., None], a[..., None] * p,
                         a[..., None] * torch.stack([p[..., 0] * p[..., 0], p[..., 0] * p[..., 1], p[..., 0] * p[..., 2],
                                                     p[..., 1] * p[..., 1], p[..., 1] * p[..., 2], p[..., 2] * p[..., 2]], -1)], -1)  # (B,M,10)
        acc = torch.zeros(B, NB * NB, 10, device=xyz.device, dtype=torch.float64).scatter_add_(1, idx[..., None].expand(-1, -1, 10), mom)
        acc = acc.permute(0, 2, 1).reshape(B, 10, NB, NB)
        acc = Fn.avg_pool2d(acc, 3, stride=1, padding=1, count_include_pad=False) * 9.0                 # 3×3 칸 이웃 합
        acc = acc.reshape(B, 10, -1).permute(0, 2, 1)
        w = acc[..., 0].clamp_min(1e-9); mu = acc[..., 1:4] / w[..., None]
        s = acc[..., 4:] / w[..., None]
        xx, xy_, xz, yy, yz, zz = s.unbind(-1)
        Cm = torch.stack([torch.stack([xx, xy_, xz], -1), torch.stack([xy_, yy, yz], -1), torch.stack([xz, yz, zz], -1)], -2)
        Cm = Cm - mu[..., :, None] * mu[..., None, :] + 1e-4 * torch.eye(3, device=xyz.device, dtype=torch.float64)
        lam, vec = torch.linalg.eigh(Cm)                                                                    # 오름차순
        lam = lam.clamp_min(1e-12); ln = lam / lam.sum(-1, keepdim=True)
        E = -(ln * ln.log()).sum(-1)
        v1 = vec[..., :, 2][..., :2]
        v1 = v1 / v1.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        valid = (acc[..., 0] > 0.05).float()
        return E.float(), valid.float(), v1.float(), lam[..., 2].float()

    def _scene(self, feature_maps, metas, tokens):
        from ....ops import feature_maps_format
        fm = feature_maps_format(feature_maps, inverse=True) if not isinstance(feature_maps[0], torch.Tensor) or feature_maps[0].dim() == 3 else feature_maps
        if isinstance(fm[0], (list, tuple)):
            if len(fm) != 1:
                raise RuntimeError(f"C2-RE: 카메라 묶음 {len(fm)} 개(1 개만 지원)")
            fm = fm[0]
        x = fm[self.c2r_level].float()
        if x.dim() != 5:
            raise RuntimeError(f"C2-RE: 특징 모양 {tuple(x.shape)}")
        B, N, C, h, w = x.shape
        o = self.g_head(x.flatten(0, 1)).reshape(B, N, -1, h, w)
        nd = len(D_BINS)
        dlog, olog, slog, feat = o[:, :, :nd], o[:, :, nd], o[:, :, nd + 1], o[:, :, nd + 2:]
        P = metas["projection_mat"].float(); wh = metas["image_wh"].float()
        us = (torch.arange(w, device=x.device, dtype=torch.float32) + 0.5) / w
        vs = (torch.arange(h, device=x.device, dtype=torch.float32) + 0.5) / h
        vv, uu = torch.meshgrid(vs, us, indexing="ij")
        u = uu[None, None] * wh[..., 0, None, None]; v = vv[None, None] * wh[..., 1, None, None]
        d = self.d_bins.view(1, 1, nd, 1, 1)
        pix = torch.stack([u[:, :, None] * d, v[:, :, None] * d, d.expand(B, N, nd, h, w), torch.ones(B, N, nd, h, w, device=x.device)], -1)
        pts = torch.einsum("bnij,bndhwj->bndhwi", torch.linalg.inv(P), pix)[..., :3]
        tocc = self._teacher_occ(tokens, x.device)
        tp = _sample(tocc, pts[..., :2].reshape(B, -1, 2)).reshape(B, N, nd, h, w)
        prob = torch.softmax(dlog + torch.tanh(self.g_tprior) * 4.0 * tp, 2)
        pk, ik = prob.topk(TOPK, dim=2)
        xyz = torch.gather(pts, 2, ik[..., None].expand(-1, -1, -1, -1, -1, 3)).reshape(B, -1, 3)
        alpha = (pk * torch.sigmoid(olog)[:, :, None]).reshape(B, -1)
        sig = (Fn.softplus(slog)[:, :, None].expand_as(pk) * 0.5 + 0.3).reshape(B, -1)
        f = feat.unsqueeze(2).expand(B, N, TOPK, CF, h, w).permute(0, 1, 2, 4, 5, 3).reshape(B, -1, CF)
        # EntON
        E, valid, v1, l1 = self._eigenentropy(xyz.detach(), alpha.detach())
        cell = torch.floor((xyz[..., :2].detach() - X0) / RES).long().clamp(0, NB - 1)
        ci = cell[..., 1] * NB + cell[..., 0]
        Ep = torch.gather(E, 1, ci); vp = torch.gather(valid, 1, ci)
        keep = 1 - vp * torch.sigmoid((Ep - self.e_tau_p) / self.e_temp)                    # 가지치기
        m = vp * torch.sigmoid((self.e_tau_s - Ep) / self.e_temp)                          # 분할 비율
        off = (0.5 * torch.gather(l1, 1, ci).clamp_min(0).sqrt())[..., None] * torch.gather(v1, 1, ci[..., None].expand(-1, -1, 2))
        xy = xyz[..., :2]
        a0 = alpha * keep
        xy_all = torch.cat([xy, xy + off, xy - off], 1)
        a_all = torch.cat([a0 * (1 - m), a0 * m * 0.5, a0 * m * 0.5], 1)
        s_all = torch.cat([sig, sig / 1.6, sig / 1.6], 1)
        f_all = torch.cat([f, f, f], 1)
        S = self._splat(xy_all, a_all, s_all, f_all)
        Eg = E.reshape(B, 1, NB, NB); Vg = valid.reshape(B, 1, NB, NB)
        th = torch.atan2(v1[..., 1], v1[..., 0]).reshape(B, 1, NB, NB)
        self._emap = torch.cat([Eg / LN3 * Vg, Vg, torch.cos(2 * th) * Vg, torch.sin(2 * th) * Vg], 1)
        self._estat = dict(prune=float((vp * (1 - keep)).sum() / vp.sum().clamp_min(1)), split=float((m).sum() / vp.sum().clamp_min(1)),
                           E_mean=float((E * valid).sum() / valid.sum().clamp_min(1)))
        return S

    def forward(self, img, feature_maps, metas):
        """C2-R forward 와 같고 E 지도가 MeanFlow 조건·잡음·손실 가중·장면 키에 들어간다(위 머리 설명)."""
        im = metas.get("img_metas") if isinstance(metas, dict) else None
        if not isinstance(im, (list, tuple)) or not all(isinstance(m, dict) and "token" in m and "scene_token" in m for m in im):
            raise RuntimeError("SparseOneDecoderDNC2RE: img_metas[*]['token','scene_token'] 필요")
        fm = [feature_maps] if isinstance(feature_maps, torch.Tensor) else feature_maps
        if not self.is_init_bank_list:
            self.init_instance_bank_list()
        bank_idx = self.run_step % self.bank_length
        with torch.autocast("cuda", enabled=False):
            S = self._scene(fm, metas, [m["token"] for m in im])
            Em = self._emap
            cond = torch.cat([S, Em], 1)
            B = S.shape[0]
            zero = torch.zeros(B, device=S.device); one = torch.ones(B, device=S.device)
            Sh = ((-self.mf(torch.zeros(B, 3, NB, NB, device=S.device), zero, one, cond)) + 1) / 2
            Sh = Sh.clamp(0, 1)
            self._key = self.k_conv(torch.cat([S, Sh], 1)) + self.k_e(Em)
            loss = {}
            if self.training:
                gt = self._gt_occ(metas, S.device)
                loss["c2r_loss_occ"] = self.c2r_w["occ"] * Fn.binary_cross_entropy(S[:, :1].clamp(1e-4, 1 - 1e-4), gt)
                x0 = self._gt_fut_occ(metas, S.device) * 2 - 1
                Ef, Vf = Em[:, :1] * LN3, Em[:, 1:2]
                sc = torch.where(Vf > 0, (Ef / LN3).clamp_min(0).sqrt().clamp(0.3, 1.0), torch.ones_like(Ef))   # 선택적 잡음 크기
                x1 = torch.randn_like(x0) * sc
                t = torch.rand(B, device=S.device); r = torch.rand(B, device=S.device)
                t, r = torch.maximum(t, r), torch.minimum(t, r)
                r = torch.where(torch.rand(B, device=S.device) < 0.75, t, r)
                z = (1 - t)[:, None, None, None] * x0 + t[:, None, None, None] * x1
                vel = x1 - x0
                u, dudt = torch.func.jvp(lambda z_, r_, t_: self.mf(z_, r_, t_, cond), (z, r, t), (vel, torch.zeros_like(r), torch.ones_like(t)))
                tgt = (vel - (t - r)[:, None, None, None] * dudt).detach()
                wc = 1 + Vf * (1 - Ef / LN3)                                                     # E 가중
                err = (((u - tgt) ** 2) * wc).mean((1, 2, 3)) / wc.mean((1, 2, 3))
                wgt = 1.0 / (err.detach() + 1e-3) ** 0.5
                loss["c2r_loss_mf"] = self.c2r_w["mf"] * (wgt * err).mean()
                for k, v in loss.items():
                    if not torch.isfinite(v):
                        raise RuntimeError(f"C2-RE 비유한 손실 {k}")
                if os.environ.get("C2RE_STAT"):
                    print(f"[C2RE] {self._estat}", flush=True)
            elif os.environ.get("C2R_FLOG"):
                prev, valid = self._warp_prev(torch.cat([S[:, :1], Sh[:, :1]], 1).detach(), metas, bank_idx)
                gt = self._gt_occ(metas, S.device)
                if gt is not None:
                    e_mf = _soft_iou_err(prev[:, 1:2], gt); e_cp = _soft_iou_err(prev[:, :1], gt); e_cur = _soft_iou_err(S[:, :1], gt)
                    with open(os.environ["C2R_FLOG"], "a") as fh:
                        for i in range(B):
                            fh.write(json.dumps(dict(token=im[i]["token"], scene=im[i]["scene_token"], valid=float(valid[i]),
                                                     e_mf=float(e_mf[i]), e_copy_prev=float(e_cp[i]), e_cur=float(e_cur[i]), **self._estat)) + "\n")
        self._c2r_loss = loss
        pd = getattr(self, "plan_diffusion", None)
        if pd is not None and hasattr(pd, "_ectx"):                      # C3-E: 계획 확산 선택적 잡음에 E 지도 전달
            pd._ectx = Em.detach()
        try:
            return SparseOneDecoderDN.forward(self, img, feature_maps, metas)
        finally:
            self._key = None
            if pd is not None and hasattr(pd, "_ectx"):
                pd._ectx = None


@HEADS.register_module()
class SparseOneDecoderDNC2RPE(SparseOneDecoderDNC2RE, SparseOneDecoderDNC2RP):
    """2 단계: C2-RE 장면(+E) + C2-RP 계획 확장(a)(b)(c), (c) 의 P 에 E 신뢰도를 곱한다."""

    def forward(self, img, feature_maps, metas):
        self._metas = metas; self._tau = None; self._kin = None
        try:
            outs = SparseOneDecoderDNC2RE.forward(self, img, feature_maps, metas)
            if self._tau is None:
                raise RuntimeError("C2-RPE: 계획 앵커 인코더 훅이 불리지 않았다")
            if not self.training and self.lam_occ > 0:
                self._rescore_occ(outs[3])
            return outs
        finally:
            self._metas = None; self._tau = None; self._kin = None; self._emap = None

    @torch.no_grad()
    def _rescore_occ(self, plan_output):
        sh = self._kin[:, -3:].float()
        conf = torch.where(self._emap[:, 1:2] > 0, 0.5 + 0.5 * (1 - self._emap[:, :1]), torch.ones_like(self._emap[:, :1]))
        z = plan_output["classification"][-1]; reg = plan_output["prediction"][-1]
        B, _, Q = z.shape
        pos = reg.float().cumsum(-2).reshape(B, Q, 6, 2)
        P = torch.zeros(B, Q, device=z.device)
        for ch, ti in enumerate((0, 1, 3)):
            p = _sample(sh[:, ch:ch + 1], pos[:, :, ti])[..., 0] * _sample(conf, pos[:, :, ti])[..., 0]
            P = torch.maximum(P, p)
        P = P.clamp(0.0, 0.999)
        lp = Fn.logsigmoid(z.float()[:, 0]) + self.lam_occ * torch.log1p(-P)
        z_new = lp - torch.log((-torch.expm1(lp)).clamp_min(1e-12))  # 수정(12-05 추가 등록 2): 부호를 clamp 안으로 — 기존은 log(-1e-12)=NaN
        plan_output["classification"][-1] = z_new[:, None].to(z.dtype)
