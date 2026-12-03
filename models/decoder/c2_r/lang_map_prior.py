# 신규(2026-12-03): 학습형 지도 사전 — 추가 등록 B. 사용자 결정 "A안도 지도 사전에 추가하자"(12-03).
# 수정(2026-12-03): 학습형 지도 사전
#   입력 = 교사(Qwen2-VL) context 은닉 중 현재 프레임 6 캠 영상 토큰(3,072 = 6 × 16 × 32, 448 × 896 입력, 2 × 2 병합 행 우선 순서)만.
#     학생 카메라 특징은 쓰지 않는다 → 지도 사전 = 언어 모델 감각(교사 경로)의 지도 추정.
#   모듈 = BEV 격자 질의(25 × 50, 1.2 m, 지도 ROI x ∈ [−15, 15]·y ∈ [−30, 30]) → 2 층 BEVFormer 식 변형 공간 교차 어텐션
#     (기준점 높이 3 개를 카메라 토큰 격자로 사영(1600 × 900 → 896 × 448 축척 sx·sy 를 반영한 lidar2img), 학습 오프셋 표본(torch grid_sample),
#     보이는 카메라 평균) + FFN → 2 배 올림 → 0.6 m 격자(50 × 100)에서 지도 3 류 점유(ped_crossing·divider·boundary) + 방향(cos 2θ, sin 2θ).
#   감독 = 정답 지도 폴리라인 래스터(점유 focal + 방향 L1), 가중 1(선택 없음), 1·2 단계 학습에서 계산.
#   사용 = C2 교사 점유 사전(_teacher_occ)의 지도 몫: 교사 점유 + tanh(g_map) · max_c 점유(분리, detach). g_map 0 초기화 → step 0 출력 = 기존 경로.
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as Fn
from mmdet.models import HEADS

from .c2re_decoder import SparseOneDecoderDNC2RE, SparseOneDecoderDNC2RPE
from .c2r_decoder import NB, RES, X0

CAM_ORDER = ["CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT"]   # = tools/teacher_v4h/head_v4h.py
GH, GW, CELL = 16, 32, 28                 # 토큰 격자(448 × 896 / 28)
IW, IH = 896.0, 448.0
N_VIS = len(CAM_ORDER) * GH * GW          # 3,072
ROI_X, ROI_Y = 15.0, 30.0                 # VectorizeMap roi_size (30, 60): x ∈ [−15, 15], y ∈ [−30, 30]
QX, QY, QRES = 25, 50, 1.2                # BEV 질의 격자
OX, OY = 2 * QX, 2 * QY                   # 출력 0.6 m 격자
Z_REF = (-2.4, -1.8, -1.2)                # 기준점 높이(라이다 좌표, 지면 ≈ −1.8 m)
N_CLS = 3


def cam_grid_coords(l2i, pts):
    """l2i (B, 6, 4, 4) = 896 × 448 축척 lidar2img, pts (B, N, 3) → 정규화 격자 좌표 (B, 6, N, 2) ∈ [−1, 1](align_corners=False), 유효 (B, 6, N).
    토큰 (i, j) 칸 = u ∈ [28 j, 28 (j + 1)), v ∈ [28 i, 28 (i + 1)) — head_v4h.cam_rays 의 칸 중심 (j + 0.5)·28 와 같은 규칙."""
    h = torch.cat([pts, torch.ones_like(pts[..., :1])], -1)
    c = torch.einsum("bkij,bnj->bkni", l2i, h)
    d = c[..., 2]
    u = c[..., 0] / d.clamp_min(1e-3); v = c[..., 1] / d.clamp_min(1e-3)
    valid = (d > 0.1) & (u >= 0) & (u < IW) & (v >= 0) & (v < IH)
    g = torch.stack([u / IW * 2 - 1, v / IH * 2 - 1], -1)
    return g, valid


class _SCA(nn.Module):
    """BEVFormer 식 변형 공간 교차 어텐션(카메라 토큰 격자 16 × 32, torch grid_sample)."""

    def __init__(self, d=256, heads=8, nz=len(Z_REF), k=2):
        super().__init__()
        self.h, self.nz, self.k = heads, nz, k
        self.off = nn.Linear(d, heads * nz * k * 2)
        self.att = nn.Linear(d, heads * nz * k)
        self.val = nn.Linear(d, d)
        self.out = nn.Linear(d, d)
        nn.init.zeros_(self.off.weight); nn.init.zeros_(self.off.bias)       # 처음엔 기준점에서 표본
        nn.init.zeros_(self.att.weight); nn.init.zeros_(self.att.bias)       # 처음엔 균등 가중

    def forward(self, q, vmap, ref, valid):
        """q (B, Nq, d), vmap (B, 6, d, GH, GW), ref (B, 6, Nq, nz, 2), valid (B, 6, Nq, nz)."""
        B, Nq, d = q.shape
        C, H, nz, k = vmap.shape[1], self.h, self.nz, self.k
        v = self.val(vmap.permute(0, 1, 3, 4, 2)).reshape(B * C, GH, GW, H, d // H).permute(0, 3, 4, 1, 2).reshape(B * C * H, d // H, GH, GW)
        off = self.off(q).reshape(B, Nq, H, nz, k, 2) * q.new_tensor([2.0 / GW, 2.0 / GH])          # 토큰 칸 단위
        w = self.att(q).reshape(B, Nq, H, nz * k).softmax(-1).reshape(B, Nq, H, nz, k)
        g = ref[:, :, :, None, :, None, :] + off[:, None]                                            # (B, 6, Nq, H, nz, k, 2)
        g = g.permute(0, 1, 3, 2, 4, 5, 6).reshape(B * C * H, Nq, nz * k, 2)
        s = Fn.grid_sample(v, g, mode="bilinear", padding_mode="zeros", align_corners=False)         # (B·6·H, d/H, Nq, nz·k)
        s = s.reshape(B, C, H, d // H, Nq, nz, k)
        m = valid.float()[:, :, None, None, :, :, None]                                               # (B, 6, 1, 1, Nq, nz, 1)
        wk = w.permute(0, 2, 1, 3, 4)[:, None, :, None]                                              # (B, 1, H, 1, Nq, nz, k)
        a = (s * wk * m).sum((5, 6)).sum(1)                                                          # (B, H, d/H, Nq)
        cnt = valid.any(-1).float().sum(1).clamp_min(1.0)                                            # (B, Nq) 보이는 카메라 수
        a = a.reshape(B, d, Nq).transpose(1, 2) / cnt[..., None]
        return self.out(a)


class LangMapPrior(nn.Module):
    def __init__(self, in_dim=1536, d=256, layers=2, heads=8, k=2):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(in_dim, d), nn.LayerNorm(d))
        self.tok_pos = nn.Parameter(torch.zeros(len(CAM_ORDER), GH * GW, d))
        nn.init.normal_(self.tok_pos, std=0.02)
        self.q = nn.Parameter(torch.zeros(QY * QX, d))
        nn.init.normal_(self.q, std=0.02)
        self.qpos = nn.Sequential(nn.Linear(2, d), nn.ReLU(inplace=True), nn.Linear(d, d))
        self.sca = nn.ModuleList([_SCA(d, heads, len(Z_REF), k) for _ in range(layers)])
        self.n1 = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])
        self.ffn = nn.ModuleList([nn.Sequential(nn.Linear(d, 2 * d), nn.ReLU(inplace=True), nn.Linear(2 * d, d)) for _ in range(layers)])
        self.n2 = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])
        self.head = nn.Sequential(nn.Conv2d(d, 64, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(64, N_CLS + 2, 1))
        nn.init.constant_(self.head[-1].bias[:N_CLS], -math.log(99.0))     # 점유 사전 확률 0.01
        xs = -ROI_X + QRES * (torch.arange(QX, dtype=torch.float32) + 0.5)
        ys = -ROI_Y + QRES * (torch.arange(QY, dtype=torch.float32) + 0.5)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")                      # 행 = y, 열 = x
        self.register_buffer("qxy", torch.stack([gx, gy], -1).reshape(-1, 2), persistent=False)

    def forward(self, vis, l2i):
        """vis (B, 3072, in_dim) 현재 프레임 6 캠 영상 토큰(CAM_ORDER, 캠마다 행 우선 16 × 32), l2i (B, 6, 4, 4) → (B, 5, OY, OX) 로짓·방향."""
        B = vis.shape[0]
        x = self.inp(vis.float()).reshape(B, len(CAM_ORDER), GH * GW, -1) + self.tok_pos[None]
        vmap = x.reshape(B, len(CAM_ORDER), GH, GW, -1).permute(0, 1, 4, 2, 3)
        nz = len(Z_REF)
        p = torch.cat([self.qxy[:, None, :].expand(-1, nz, -1), self.qxy.new_tensor(Z_REF)[None, :, None].expand(self.qxy.shape[0], -1, -1)], -1)
        p = p.reshape(1, -1, 3).expand(B, -1, -1)
        ref, valid = cam_grid_coords(l2i.float(), p)                         # (B, 6, Nq·nz, 2)
        Nq = self.qxy.shape[0]
        ref = ref.reshape(B, len(CAM_ORDER), Nq, nz, 2); valid = valid.reshape(B, len(CAM_ORDER), Nq, nz)
        q = self.q[None].expand(B, -1, -1) + self.qpos(self.qxy / self.qxy.new_tensor([ROI_X, ROI_Y]))[None]
        for sca, n1, ffn, n2 in zip(self.sca, self.n1, self.ffn, self.n2):
            q = n1(q + sca(q, vmap, ref, valid))
            q = n2(q + ffn(q))
        f = q.transpose(1, 2).reshape(B, -1, QY, QX)
        f = Fn.interpolate(f, scale_factor=2, mode="bilinear", align_corners=False)
        return self.head(f)


def map_gt_raster(pts_list, lab_list, dev, thr=0.45):
    """정답 지도(표본별 (M, P_perm, 20, 2) 점·(M,) 류) → 점유 (B, 3, OY, OX)·방향 목표 (B, 2, OY, OX)(cos 2θ, sin 2θ, 무방향). 순열 0 사용."""
    xs = -ROI_X + 0.6 * (torch.arange(OX, device=dev, dtype=torch.float32) + 0.5)
    ys = -ROI_Y + 0.6 * (torch.arange(OY, device=dev, dtype=torch.float32) + 0.5)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    c = torch.stack([gx, gy], -1).reshape(-1, 2)                               # (OY·OX, 2)
    occ, dirt = [], []
    for pts, lab in zip(pts_list, lab_list):
        o = torch.zeros(N_CLS, c.shape[0], device=dev); dv = torch.zeros(2, c.shape[0], device=dev); best = torch.full((c.shape[0],), 1e9, device=dev)
        if pts.numel() > 0:
            P = pts.to(dev).float()[:, 0]                                       # (M, 20, 2)
            a, b = P[:, :-1].reshape(-1, 2), P[:, 1:].reshape(-1, 2)            # 선분 (S, 2)
            sl = lab.to(dev).long()[:, None].expand(-1, P.shape[1] - 1).reshape(-1)
            ab = b - a
            L2 = (ab * ab).sum(-1).clamp_min(1e-6)
            t = (((c[:, None] - a[None]) * ab[None]).sum(-1) / L2[None]).clamp(0, 1)
            dist = (c[:, None] - (a[None] + t[..., None] * ab[None])).norm(dim=-1)   # (cells, S)
            for k in range(N_CLS):
                dk = torch.where(sl[None] == k, dist, torch.full_like(dist, 1e9))
                o[k] = (dk.min(1).values <= thr).float()
            dmin, idx = dist.min(1)
            th = torch.atan2(ab[idx, 1], ab[idx, 0])
            dv = torch.stack([torch.cos(2 * th), torch.sin(2 * th)], 0)
            best = dmin
        occ.append(o.reshape(N_CLS, OY, OX)); dirt.append(torch.cat([dv, (best <= thr).float()[None]], 0).reshape(3, OY, OX))
    occ = torch.stack(occ); dd = torch.stack(dirt)
    return occ, dd[:, :2], dd[:, 2:]


def focal(logit, tgt, alpha=0.25, gamma=2.0):
    p = torch.sigmoid(logit)
    ce = Fn.binary_cross_entropy_with_logits(logit, tgt, reduction="none")
    pt = p * tgt + (1 - p) * (1 - tgt)
    a = alpha * tgt + (1 - alpha) * (1 - tgt)
    return (a * (1 - pt) ** gamma * ce).sum() / tgt.sum().clamp_min(1.0)


class _LangMapMixin:
    """C2-RE / C2-RPE 의 교사 점유 사전에 학습형 지도 몫을 더한다(교사 영상 토큰 → BEV 지도)."""

    def __init__(self, lang_map=None, **kwargs):
        super().__init__(**kwargs)
        cfg = dict(lang_map or {})
        self.lm_w = dict(occ=float(cfg.pop("w_occ", 1.0)), dir=float(cfg.pop("w_dir", 1.0)))
        self.lang_map = LangMapPrior(**cfg)
        self.g_map = nn.Parameter(torch.zeros(()))                           # 0 초기화 게이트
        self._lm_occ = None

    def _teacher_occ(self, tokens, dev):
        t = super()._teacher_occ(tokens, dev)
        if self._lm_occ is None:
            raise RuntimeError("학습형 지도 사전: _lm_occ 없음(forward 순서 오류)")
        return (t + torch.tanh(self.g_map) * self._lm_occ).clamp(0.0, 1.0)

    def _lm_forward(self, metas):
        qh = metas.get("qwen_hidden"); l2i = metas.get("teacher_l2i")
        if qh is None or l2i is None:
            raise RuntimeError("학습형 지도 사전: metas 에 qwen_hidden·teacher_l2i 필요")
        qt = metas.get("qwen_type")
        if qt is not None and bool((qt[:, :N_VIS] != 0).any()):
            raise RuntimeError("학습형 지도 사전: qwen_hidden 앞 3,072 행이 context 가 아니다")
        with torch.autocast("cuda", enabled=False):
            out = self.lang_map(qh[:, :N_VIS], l2i.to(qh.device))
            occ = torch.sigmoid(out[:, :N_CLS]).amax(1, keepdim=True).detach()   # 분리: C2 쪽 기울기는 지도 모듈로 가지 않는다
            B = occ.shape[0]
            dev = occ.device
            c = X0 + RES * (torch.arange(NB, device=dev, dtype=torch.float32) + 0.5)
            gy, gx = torch.meshgrid(c, c, indexing="ij")
            grid = torch.stack([gx / ROI_X, gy / ROI_Y], -1)[None].expand(B, -1, -1, -1)
            self._lm_occ = Fn.grid_sample(occ, grid, mode="bilinear", padding_mode="zeros", align_corners=False)   # (B, 1, NB, NB)
            loss = {}
            if self.training:
                g_occ, g_dir, g_m = map_gt_raster(metas["gt_map_pts"], metas["gt_map_labels"], dev)
                loss["lm_loss_occ"] = self.lm_w["occ"] * focal(out[:, :N_CLS], g_occ)
                dpred = torch.tanh(out[:, N_CLS:])
                loss["lm_loss_dir"] = self.lm_w["dir"] * ((dpred - g_dir).abs() * g_m).sum() / (2 * g_m.sum()).clamp_min(1.0)
                for k, v in loss.items():
                    if not torch.isfinite(v):
                        raise RuntimeError(f"학습형 지도 사전 비유한 손실 {k}")
                if os.environ.get("LM_STAT"):
                    print(f"[LM] occ_pos={float(g_occ.mean()):.4f} pred={float(torch.sigmoid(out[:, :N_CLS]).mean()):.4f} g_map={float(self.g_map):.4f}", flush=True)
        return loss

    def forward(self, img, feature_maps, metas):
        lm_loss = self._lm_forward(metas)
        try:
            out = super().forward(img, feature_maps, metas)
        finally:
            self._lm_occ = None
        if self.training:
            self._c2r_loss.update(lm_loss)
        return out


@HEADS.register_module()
class SparseOneDecoderDNC2RE_LM(_LangMapMixin, SparseOneDecoderDNC2RE):
    """1 단계: C2-RE + 학습형 지도 사전."""


@HEADS.register_module()
class SparseOneDecoderDNC2RPE_LM(_LangMapMixin, SparseOneDecoderDNC2RPE):
    """2 단계·평가: C2-RPE + 학습형 지도 사전."""
