# 수정(2026-12-03): 교사 v4H — 새 파일. Qwen2-VL 18 층 은닉 상태(현재 프레임 6 캠 영상 토큰) 위 DETR 형 3D 회귀 머리.
"""설계 = docs/teacher_reghead_design_20261203.md §2. 입력 = LLM 18 층 출력(학생 캐시 context 폴더와 같은 층) 중 현재 프레임 6 캠 영상
토큰 6 × 16 × 32 = 3,072 개(v4 448×896, 처리기 병합 뒤 행 우선 순서). 이 토큰들은 인과 어텐션으로 과거 프레임(t−1.0 s) 토큰·
지시문 앞부분을 이미 본 상태다.
키 위치 부호화 = 카메라 광선(보정값으로 계산한 라이다 좌표 방향 + 카메라 원점, 푸리에 특징 → MLP) + 학습 카메라 임베딩.
쿼리 N = 300(학습 GT 표본당 최대 116), 참조점(x, y) 은 층마다 갱신(이전 층 참조점은 detach — Deformable-DETR 반복 정제와 같은 규칙).
하위 머리(층 공유, 각 2 층 MLP):
  cls 10(시그모이드 focal) | center Δx Δy z | size log l,w,h | heading sin,cos |
  distance: log r_center, log r_near + 라플라스 척도 2 (전용 거리 머리) |
  speed: vx, vy, |v|, v_radial(원점 시선 방향 성분) + 라플라스 척도 4 (전용 속도 머리) |
  disp: 1/2/3 s 누적 변위 6.
손실 = 층마다 헝가리안 짝(비용 = 2·focal + 0.25·L1 중심[m]) 뒤 focal 2.0, 중심 L1 0.25, z 0.25, 크기 1.0, 방향 1.0,
  거리 라플라스 NLL(로그 거리) 1.0, 속도 라플라스 NLL(m/s) 0.5(GT 속도 NaN 은 제외), 변위 L1 0.1(마스크 유효만). 6 층 평균.
모든 계산 fp32(프로젝트 규칙)."""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CLASSES = ["car", "truck", "construction_vehicle", "bus", "trailer", "barrier", "motorcycle", "bicycle", "pedestrian", "traffic_cone"]
CAM_ORDER = ["CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT"]
GRID_H, GRID_W, CELL = 16, 32, 28            # 448×896 / (14 패치 × 2 병합)
IMG_W, IMG_H, SRC_W, SRC_H = 896, 448, 1600, 900
R_MAX = 50.0
N_TOK = len(CAM_ORDER) * GRID_H * GRID_W     # 3,072
W = dict(cls=2.0, ctr=0.25, z=0.25, size=1.0, yaw=1.0, dist=1.0, speed=0.5, disp=0.1)
COST_CLS, COST_CTR = 2.0, 0.25


def cam_rays(calib):
    """calib: {cam: (R s2l, t s2l, K)} → (3072, 6) [광선 방향(단위) 3, 카메라 원점 3], 라이다 좌표. 토큰 중심 화소를 원본 해상도로 되돌린다."""
    jj, ii = np.meshgrid(np.arange(GRID_W), np.arange(GRID_H))
    u = (jj.reshape(-1) + 0.5) * CELL * SRC_W / IMG_W
    v = (ii.reshape(-1) + 0.5) * CELL * SRC_H / IMG_H
    out = []
    for c in CAM_ORDER:
        R, t, K = [np.asarray(x, np.float64) for x in calib[c]]
        d = np.linalg.inv(K) @ np.stack([u, v, np.ones_like(u)])
        d = (R @ d).T
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        out.append(np.concatenate([d, np.repeat(t[None], len(d), 0)], 1))
    return np.concatenate(out, 0).astype(np.float32)


def fourier(x, n=8):
    f = (2.0 ** torch.arange(n, device=x.device, dtype=x.dtype)) * math.pi
    xf = x[..., None] * f
    return torch.cat([x, xf.sin().flatten(-2), xf.cos().flatten(-2)], -1)


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(inplace=True), nn.Linear(h, o))


class Layer(nn.Module):
    def __init__(self, d, nh, ff, drop=0.0):
        super().__init__()
        self.sa = nn.MultiheadAttention(d, nh, dropout=drop, batch_first=True)
        self.ca = nn.MultiheadAttention(d, nh, dropout=drop, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.ReLU(inplace=True), nn.Linear(ff, d))
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)

    def forward(self, q, qpos, k, v):
        x = q + qpos
        q = self.n1(q + self.sa(x, x, q, need_weights=False)[0])
        q = self.n2(q + self.ca(q + qpos, k, v, need_weights=False)[0])
        return self.n3(q + self.ff(q))


class RegHead3D(nn.Module):
    def __init__(self, d_in=1536, d=256, nh=8, ff=1024, n_layers=6, n_q=300, n_cls=10, seed=0):
        super().__init__()
        self.n_q, self.n_cls = n_q, n_cls
        self.inp = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d))
        self.kpe = mlp(6 * 17, d, d)
        self.cam = nn.Embedding(len(CAM_ORDER), d)
        self.qfeat = nn.Embedding(n_q, d)
        g = torch.Generator().manual_seed(seed)
        r = torch.sqrt(torch.rand(n_q, generator=g)) * 0.95; a = torch.rand(n_q, generator=g) * 2 * math.pi
        ref = torch.stack([r * a.cos(), r * a.sin()], 1)                     # 반지름 50 m 원판 균일(정규화 좌표)
        self.ref0 = nn.Parameter(torch.atanh(ref.clamp(-0.99, 0.99)))
        self.qpe = mlp(2 * 17, d, d)
        self.layers = nn.ModuleList([Layer(d, nh, ff) for _ in range(n_layers)])
        self.h_cls = mlp(d, d, n_cls)
        self.h_ctr = mlp(d, d, 3)          # Δx Δy (정규화), z(m)
        self.h_size = mlp(d, d, 3)
        self.h_yaw = mlp(d, d, 2)
        self.h_dist = mlp(d, d, 4)         # log r_c, log r_near, log b_c, log b_near
        self.h_speed = mlp(d, d, 8)        # vx vy |v| v_rad + log b ×4
        self.h_disp = mlp(d, d, 6)
        nn.init.constant_(self.h_cls[-1].bias, -math.log((1 - 0.01) / 0.01))
        nn.init.zeros_(self.h_ctr[-1].weight); nn.init.zeros_(self.h_ctr[-1].bias)
        cam_id = torch.arange(len(CAM_ORDER)).repeat_interleave(GRID_H * GRID_W)
        self.register_buffer("cam_id", cam_id, persistent=False)

    def forward(self, feats, rays):
        """feats (B, 3072, 1536), rays (B, 3072, 6) → 층별 출력 목록."""
        B = feats.shape[0]
        v = self.inp(feats.float())
        k = v + self.kpe(fourier(rays.float())) + self.cam(self.cam_id)[None]
        q = self.qfeat.weight[None].expand(B, -1, -1)
        ref = torch.tanh(self.ref0)[None].expand(B, -1, -1)
        outs = []
        for L in self.layers:
            q = L(q, self.qpe(fourier(ref)), k, v)
            c = self.h_ctr(q)
            xy = torch.tanh(torch.atanh(ref.clamp(-0.999, 0.999)) + c[..., :2])
            o = dict(logits=self.h_cls(q), xy=xy * R_MAX, z=c[..., 2], size=self.h_size(q), yaw=self.h_yaw(q),
                     dist=self.h_dist(q), speed=self.h_speed(q), disp=self.h_disp(q), q=q)
            outs.append(o)
            ref = xy.detach()
        return outs


def focal(logits, tgt, alpha=0.25, gamma=2.0):
    p = logits.sigmoid()
    ce = F.binary_cross_entropy_with_logits(logits, tgt, reduction="none")
    pt = p * tgt + (1 - p) * (1 - tgt)
    return (alpha * tgt + (1 - alpha) * (1 - tgt)) * ce * (1 - pt) ** gamma


def laplace_nll(mu, logb, y):
    logb = logb.clamp(-5.0, 5.0)
    return (y - mu).abs() * torch.exp(-logb) + logb


@torch.no_grad()
def match(o, gt, b):
    from scipy.optimize import linear_sum_assignment
    n = len(gt["cls"])
    if n == 0:
        return np.zeros(0, int), np.zeros(0, int)
    lg = o["logits"][b]
    p = lg.sigmoid()
    pos = 0.25 * (1 - p) ** 2 * (-(p + 1e-8).log()); neg = 0.75 * p ** 2 * (-(1 - p + 1e-8).log())
    cc = (pos - neg)[:, gt["cls"]]
    cx = torch.cdist(o["xy"][b], gt["box"][:, :2], p=1)
    C = (COST_CLS * cc + COST_CTR * cx).cpu().numpy()
    if not np.isfinite(C).all():
        raise FloatingPointError("헝가리안 비용 비유한 — 원인 진단 필요")
    return linear_sum_assignment(C)


def set_loss(outs, gts):
    """gts: 표본별 dict(텐서, 장치 위). 반환 (총 손실, 항목별 dict)."""
    tot, parts = 0.0, {}
    n_gt = max(sum(len(g["cls"]) for g in gts), 1)
    for o in outs:
        B, Q, C = o["logits"].shape
        tgt = torch.zeros_like(o["logits"])
        acc = {k: o["logits"].new_zeros(()) for k in W}
        for b, g in enumerate(gts):
            qi, gi = match(o, g, b)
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
            acc["dist"] = acc["dist"] + laplace_nll(dd[:, :2], dd[:, 2:], ry).sum()
            vel = g["vel"][gi]; vm = torch.isfinite(vel).all(1)
            if vm.any():
                sp = o["speed"][b, qi][vm]; vv = vel[vm]
                u = box[vm, :2] / box[vm, :2].norm(dim=1, keepdim=True).clamp_min(1e-3)
                vy = torch.stack([vv[:, 0], vv[:, 1], vv.norm(dim=1), (vv * u).sum(1)], 1)
                acc["speed"] = acc["speed"] + laplace_nll(sp[:, :4], sp[:, 4:], vy).sum()
            dm = g["disp_m"][gi]
            if dm.any():
                pd_ = o["disp"][b, qi].view(-1, 3, 2)
                acc["disp"] = acc["disp"] + ((pd_ - g["disp"][gi]).abs().sum(-1) * dm).sum()
        acc["cls"] = focal(o["logits"], tgt).sum()
        for k in W:
            v = acc[k] / n_gt
            parts[k] = parts.get(k, 0.0) + float(v.detach()) / len(outs)
            tot = tot + W[k] * v / len(outs)
    return tot, parts


def gt_to_device(g, device):
    return dict(cls=torch.as_tensor(g["cls"], device=device), box=torch.as_tensor(g["box"], device=device),
                vel=torch.as_tensor(g["vel"], device=device), r_c=torch.as_tensor(g["r_c"], device=device),
                r_near=torch.as_tensor(g["r_near"], device=device), disp=torch.as_tensor(g["disp"], device=device),
                disp_m=torch.as_tensor(g["disp_m"], device=device))


@torch.no_grad()
def decode(outs, b=0):
    """마지막 층 → 질의별 (점수, 클래스, x, y, ...) numpy dict. 질의마다 최고 클래스 하나."""
    o = outs[-1]
    p = o["logits"][b].sigmoid()
    sc, cl = p.max(-1)
    xy = o["xy"][b]; dist = o["dist"][b]; sp = o["speed"][b]
    return dict(score=sc.cpu().numpy(), cls=cl.cpu().numpy(), x=xy[:, 0].cpu().numpy(), y=xy[:, 1].cpu().numpy(),
                z=o["z"][b].cpu().numpy(), size=o["size"][b].exp().cpu().numpy(),
                yaw=torch.atan2(o["yaw"][b][:, 0], o["yaw"][b][:, 1]).cpu().numpy(),
                r_c=dist[:, 0].exp().cpu().numpy(), r_near=dist[:, 1].exp().cpu().numpy(),
                r_c_b=dist[:, 2].exp().cpu().numpy(), vx=sp[:, 0].cpu().numpy(), vy=sp[:, 1].cpu().numpy(),
                speed=sp[:, 2].cpu().numpy(), v_rad=sp[:, 3].cpu().numpy(), v_b=sp[:, 4:6].exp().mean(-1).cpu().numpy(),
                disp=o["disp"][b].view(-1, 3, 2).cpu().numpy())


def current_frame_feats(hidden, input_ids, image_token_id, n_frames=2):
    """hidden (B, L, D) → (B, 3072, D): 각 표본의 영상 토큰 중 마지막 6 장(= prev_first 순서의 현재 프레임)."""
    out = []
    for b in range(hidden.shape[0]):
        pos = (input_ids[b] == image_token_id).nonzero(as_tuple=True)[0]
        if len(pos) != N_TOK * n_frames:
            raise ValueError(f"영상 토큰 {len(pos)} != {N_TOK * n_frames}")
        out.append(hidden[b, pos[-N_TOK:]])
    return torch.stack(out, 0)
