# 수정(2026-12-03): 센서 감독 교사 v4HS — 새 파일. v4H 머리(head_v4h.RegHead3D, 무수정 import)에 센서 감독 손실을 더한다.
"""(1) TokHead: v4H 머리와 같은 18 층 현재 프레임 영상 토큰 3,072 개 위 가벼운 조밀 머리(토큰마다 독립, 2 층 MLP + 광선 부호화).
      출력 = 깊이 32 구간 로짓, log 중앙값 깊이(μ, log b), log 최소 깊이(μ, log b), 시선 속도(μ, log b).
(2) set_loss_hs: head_v4h.set_loss 와 같은 짝·같은 머리 손실(코드 사본, 값 동일 — 스모크에서 head_v4h.set_loss 와 비교)
      + 같은 짝에서 물체별 센서 항: 레이더 v_radial(속도 머리 3 번 출력, 척도 7 번) 라플라스 NLL, LiDAR r_near(거리 머리 1 번, 척도 3 번,
      log m) 라플라스 NLL. 6 층 평균, 유효 정답 수로 정규화.
(3) sensor_loss: 토큰 항(깊이 분포 soft CE + log 중앙값·최솟값 라플라스 NLL, LiDAR 가중 1·DA 가중 0.3; 시선 속도 라플라스 NLL) + 물체 항.
    L_s = depth_ce + dmed + dmin + 0.5·vr_tok + 0.5·vr_obj + 1.0·rnear_obj   (속도 0.5·거리 1.0 = v4H 머리 가중 W 와 같은 비율)
모든 계산 fp32."""
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "tools/teacher_v4h"))
import head_v4h as H  # noqa: E402

NB = 32
W_DA = 0.3
WS = dict(depth_ce=1.0, dmed=1.0, dmin=1.0, vr_tok=0.5, vr_obj=0.5, rnear_obj=1.0)


class TokHead(nn.Module):
    def __init__(self, d_in=1536, d=256, nb=NB):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d))
        self.kpe = H.mlp(6 * 17, d, d)
        self.body = nn.Sequential(nn.GELU(), nn.Linear(d, d), nn.GELU())
        self.out = nn.Linear(d, nb + 6)
        self.nb = nb

    def forward(self, feats, rays):
        x = self.inp(feats.float()) + self.kpe(H.fourier(rays.float()))
        y = self.out(self.body(x))
        return dict(logits=y[..., :self.nb], dmed=y[..., self.nb:self.nb + 2], dmin=y[..., self.nb + 2:self.nb + 4],
                    vr=y[..., self.nb + 4:self.nb + 6])


def set_loss_hs(outs, gts, objs):
    """head_v4h.set_loss 사본(같은 짝·값) + 물체 센서 항. objs: 표본별 dict(r_L_near (n,), vr_radar (n,)) 텐서(NaN = 측정 없음)."""
    tot, parts = 0.0, {}
    sens = {"vr_obj": 0.0, "rnear_obj": 0.0}
    n_gt = max(sum(len(g["cls"]) for g in gts), 1)
    n_vr = max(sum(int(torch.isfinite(o["vr_radar"]).sum()) for o in objs), 1)
    n_rl = max(sum(int(torch.isfinite(o["r_L_near"]).sum()) for o in objs), 1)
    for o in outs:
        B, Q, C = o["logits"].shape
        tgt = torch.zeros_like(o["logits"])
        acc = {k: o["logits"].new_zeros(()) for k in H.W}
        s_vr = o["logits"].new_zeros(()); s_rl = o["logits"].new_zeros(())
        for b, g in enumerate(gts):
            qi, gi = H.match(o, g, b)
            if len(qi) == 0:
                continue
            qi = torch.as_tensor(qi, device=tgt.device); gi = torch.as_tensor(gi, device=tgt.device)
            tgt[b, qi, g["cls"][gi]] = 1.0
            box = g["box"][gi]
            acc["ctr"] = acc["ctr"] + (o["xy"][b, qi] - box[:, :2]).abs().sum()
            acc["z"] = acc["z"] + (o["z"][b, qi] - box[:, 2]).abs().sum()
            acc["size"] = acc["size"] + (o["size"][b, qi] - box[:, 3:6].clamp_min(0.05).log()).abs().sum()
            acc["yaw"] = acc["yaw"] + (o["yaw"][b, qi] - torch.stack([box[:, 6].sin(), box[:, 6].cos()], 1)).abs().sum()
            dd = o["dist"][b, qi]
            ry = torch.stack([g["r_c"][gi].clamp_min(0.1).log(), g["r_near"][gi].clamp_min(0.1).log()], 1)
            acc["dist"] = acc["dist"] + H.laplace_nll(dd[:, :2], dd[:, 2:], ry).sum()
            vel = g["vel"][gi]; vm = torch.isfinite(vel).all(1)
            if vm.any():
                sp = o["speed"][b, qi][vm]; vv = vel[vm]
                u = box[vm, :2] / box[vm, :2].norm(dim=1, keepdim=True).clamp_min(1e-3)
                vy = torch.stack([vv[:, 0], vv[:, 1], vv.norm(dim=1), (vv * u).sum(1)], 1)
                acc["speed"] = acc["speed"] + H.laplace_nll(sp[:, :4], sp[:, 4:], vy).sum()
            dm = g["disp_m"][gi]
            if dm.any():
                pd_ = o["disp"][b, qi].view(-1, 3, 2)
                acc["disp"] = acc["disp"] + ((pd_ - g["disp"][gi]).abs().sum(-1) * dm).sum()
            # 수정(2026-12-03): 센서 감독 교사 v4HS — 같은 짝의 물체별 레이더 v_radial · LiDAR r_near
            vr = objs[b]["vr_radar"][gi]; mv = torch.isfinite(vr)
            if mv.any():
                sp = o["speed"][b, qi][mv]
                s_vr = s_vr + H.laplace_nll(sp[:, 3], sp[:, 7], vr[mv]).sum()
            rl = objs[b]["r_L_near"][gi]; ml = torch.isfinite(rl)
            if ml.any():
                d2 = o["dist"][b, qi][ml]
                s_rl = s_rl + H.laplace_nll(d2[:, 1], d2[:, 3], rl[ml].clamp_min(0.1).log()).sum()
        acc["cls"] = H.focal(o["logits"], tgt).sum()
        for k in H.W:
            v = acc[k] / n_gt
            parts[k] = parts.get(k, 0.0) + float(v.detach()) / len(outs)
            tot = tot + H.W[k] * v / len(outs)
        sens["vr_obj"] = sens["vr_obj"] + s_vr / n_vr / len(outs)
        sens["rnear_obj"] = sens["rnear_obj"] + s_rl / n_rl / len(outs)
    return tot, parts, sens


def token_terms(to, tt):
    """to: TokHead 출력, tt: dict(hist (B,T,NB), dmin, dmed (B,T) m, src (B,T) u8, vr (B,T) NaN)."""
    src = tt["src"]
    w = torch.where(src == 1, 1.0, torch.where(src == 2, W_DA, 0.0)).float()
    sw = w.sum().clamp_min(1.0)
    logp = F.log_softmax(to["logits"], -1)
    ce = -(tt["hist"].float() * logp).sum(-1)
    m = src > 0
    ld_med = torch.where(m, tt["dmed"].float(), torch.ones_like(w)).clamp(0.5, 200.0).log()
    ld_min = torch.where(m, tt["dmin"].float(), torch.ones_like(w)).clamp(0.5, 200.0).log()
    nll_med = H.laplace_nll(to["dmed"][..., 0], to["dmed"][..., 1], ld_med)
    nll_min = H.laplace_nll(to["dmin"][..., 0], to["dmin"][..., 1], ld_min)
    vr = tt["vr"].float(); mv = torch.isfinite(vr)
    nll_vr = H.laplace_nll(to["vr"][..., 0], to["vr"][..., 1], torch.where(mv, vr, torch.zeros_like(vr)))
    nv = mv.sum().clamp_min(1)
    return dict(depth_ce=(ce * w).sum() / sw, dmed=(nll_med * w).sum() / sw, dmin=(nll_min * w).sum() / sw,
                vr_tok=(nll_vr * mv).sum() / nv)


def sensor_total(tok_parts, obj_parts):
    allp = dict(tok_parts, **obj_parts)
    tot = sum(WS[k] * allp[k] for k in WS)
    return tot, {k: float(torch.as_tensor(v).detach()) for k, v in allp.items()}
