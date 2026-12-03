# 수정(2026-12-03): 교사 mfhead — 새 파일(head_v4h.py 사본에서 시작, v4H 파일은 무수정). 기존 v2 교사 캐시(18 층, 동결)의 영상 토큰을
#   현재 + 과거 3 키프레임(t, t−0.5, t−1.0, t−1.5 s) 쌓아 읽는 다중 프레임 DETR 형 3D 회귀 머리. 손실·짝·해독은 v4H 와 같다.
"""설계 = docs/teacher_mfhead_prereg_20261203.md. 입력 = data/nuscenes/teacher_mfhead_vis(캐시 context[:1080], 6 캠 × 10 × 18 행 우선, 280×504).
v4H 와 다른 점(모두 '# 수정(2026-12-03)' 표시):
  - 격자 10 × 18(v2 교사 156,800 화소 = 280×504, 14 패치 × 2 병합), 프레임 4 장.
  - 광선(방향·원점)을 과거 프레임 라이다 → 현재 라이다 좌표로 옮긴다(ego pose·lidar2ego, infos) → 자차 운동 보정된 위치 부호화.
  - 프레임 부호화 = 학습 프레임 색인 임베딩 + MLP[실제 Δt, 자차 Δx, Δy, sin Δψ, cos Δψ].
  - 값(V)에도 위치 부호화를 더한다(키 = 값) → 프레임별 어텐션 출력이 물체 광선 위치를 담아 차분(속도)을 계산할 수 있게.
  - 교차 어텐션을 프레임마다 따로(가중치 공유) 하고 [프레임 4 출력, 유효 표시] 를 선형 융합 → 시간 차분을 명시적으로 만든다.
    장면 시작으로 없는 과거 프레임은 출력을 0 으로 지우고 유효 표시 0(장면 경계를 넘지 않는다).
모든 계산 fp32."""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CLASSES = ["car", "truck", "construction_vehicle", "bus", "trailer", "barrier", "motorcycle", "bicycle", "pedestrian", "traffic_cone"]
CAM_ORDER = ["CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT"]
GRID_H, GRID_W, CELL = 10, 18, 28            # 수정(2026-12-03): v2 교사 280×504 / (14 패치 × 2 병합)
IMG_W, IMG_H, SRC_W, SRC_H = 504, 280, 1600, 900
R_MAX = 50.0
N_FR = 4                                     # 수정(2026-12-03): t, t−0.5, t−1.0, t−1.5 s
N_TOK = len(CAM_ORDER) * GRID_H * GRID_W     # 1,080
W = dict(cls=2.0, ctr=0.25, z=0.25, size=1.0, yaw=1.0, dist=1.0, speed=0.5, disp=0.1)
COST_CLS, COST_CTR = 2.0, 0.25


def cam_rays(calib, R_rel=np.eye(3), t_rel=np.zeros(3)):
    """calib: {cam: (R s2l, t s2l, K)} (그 프레임 라이다 좌표) → (1080, 6) [광선 방향(단위) 3, 카메라 원점 3].
    수정(2026-12-03): R_rel, t_rel = 그 프레임 라이다 → 현재 라이다 변환(자차 운동 보정)."""
    jj, ii = np.meshgrid(np.arange(GRID_W), np.arange(GRID_H))
    u = (jj.reshape(-1) + 0.5) * CELL * SRC_W / IMG_W
    v = (ii.reshape(-1) + 0.5) * CELL * SRC_H / IMG_H
    out = []
    for c in CAM_ORDER:
        R, t, K = [np.asarray(x, np.float64) for x in calib[c]]
        d = np.linalg.inv(K) @ np.stack([u, v, np.ones_like(u)])
        d = (R_rel @ R @ d).T
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        o = R_rel @ t + t_rel
        out.append(np.concatenate([d, np.repeat(o[None], len(d), 0)], 1))
    return np.concatenate(out, 0).astype(np.float32)


def fourier(x, n=8):
    f = (2.0 ** torch.arange(n, device=x.device, dtype=x.dtype)) * math.pi
    xf = x[..., None] * f
    return torch.cat([x, xf.sin().flatten(-2), xf.cos().flatten(-2)], -1)


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(inplace=True), nn.Linear(h, o))


class Layer(nn.Module):
    """수정(2026-12-03): 교차 어텐션을 프레임별로(가중치 공유) 하고 선형 융합."""
    def __init__(self, d, nh, ff, n_fr=N_FR, drop=0.0):
        super().__init__()
        self.sa = nn.MultiheadAttention(d, nh, dropout=drop, batch_first=True)
        self.ca = nn.MultiheadAttention(d, nh, dropout=drop, batch_first=True)
        self.fuse = nn.Linear(n_fr * d + n_fr, d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.ReLU(inplace=True), nn.Linear(ff, d))
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)

    def forward(self, q, qpos, k, v, fmask):
        """q (B,Q,d), k·v (B,F,N,d), fmask (B,F) float(1 = 유효)."""
        B, Fn, N, d = k.shape
        x = q + qpos
        q = self.n1(q + self.sa(x, x, q, need_weights=False)[0])
        qq = (q + qpos)[:, None].expand(B, Fn, -1, -1).reshape(B * Fn, -1, d)
        a = self.ca(qq, k.reshape(B * Fn, N, d), v.reshape(B * Fn, N, d), need_weights=False)[0].view(B, Fn, -1, d)
        a = a * fmask[:, :, None, None]
        Q = a.shape[2]
        cat = torch.cat([a.permute(0, 2, 1, 3).reshape(B, Q, Fn * d), fmask[:, None, :].expand(B, Q, Fn)], -1)
        q = self.n2(q + self.fuse(cat))
        return self.n3(q + self.ff(q))


class RegHead3D(nn.Module):
    def __init__(self, d_in=1536, d=256, nh=8, ff=1024, n_layers=6, n_q=300, n_cls=10, n_fr=N_FR, seed=0):
        super().__init__()
        self.n_q, self.n_cls, self.n_fr = n_q, n_cls, n_fr
        self.inp = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d))
        self.kpe = mlp(6 * 17, d, d)
        self.cam = nn.Embedding(len(CAM_ORDER), d)
        self.frame = nn.Embedding(n_fr, d)                 # 수정(2026-12-03): 프레임 색인
        self.fmeta = mlp(5 * 17, d, d)                     # 수정(2026-12-03): Δt·자차 Δx Δy·sin cos Δψ
        self.qfeat = nn.Embedding(n_q, d)
        g = torch.Generator().manual_seed(seed)
        r = torch.sqrt(torch.rand(n_q, generator=g)) * 0.95; a = torch.rand(n_q, generator=g) * 2 * math.pi
        ref = torch.stack([r * a.cos(), r * a.sin()], 1)                     # 반지름 50 m 원판 균일(정규화 좌표)
        self.ref0 = nn.Parameter(torch.atanh(ref.clamp(-0.99, 0.99)))
        self.qpe = mlp(2 * 17, d, d)
        self.layers = nn.ModuleList([Layer(d, nh, ff, n_fr) for _ in range(n_layers)])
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

    def forward(self, feats, rays, fmeta, fmask):
        """feats (B,F,1080,1536), rays (B,F,1080,6) 현재 라이다 좌표, fmeta (B,F,5), fmask (B,F) → 층별 출력 목록."""
        B = feats.shape[0]
        fmask = fmask.float()
        r = rays.float()
        r = torch.cat([r[..., :3], r[..., 3:] / 10.0], -1)          # 수정(2026-12-03): 원점 m → /10 (자차 이동 수 m~십수 m)
        fm = fmeta.float() * fmeta.new_tensor([1.0, 0.1, 0.1, 1.0, 1.0])
        fe = self.frame.weight[None] + self.fmeta(fourier(fm))      # (B,F,d)
        x = self.inp(feats.float())
        k = x + self.kpe(fourier(r)) + self.cam(self.cam_id)[None, None] + fe[:, :, None]
        v = k                                                        # 수정(2026-12-03): 값에도 위치·프레임 부호화
        q = self.qfeat.weight[None].expand(B, -1, -1)
        ref = torch.tanh(self.ref0)[None].expand(B, -1, -1)
        outs = []
        for L in self.layers:
            q = L(q, self.qpe(fourier(ref)), k, v, fmask)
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
def match_batch(o, gts):
    """수정(2026-12-03): v4H match 와 같은 비용(2·focal 비용 + 0.25·L1 중심)·같은 헝가리안. 배치 전체 비용을 GPU 에서 한 번에 만들고
    CPU 로 한 번만 옮긴다(표본마다 동기화하던 v4H 경로가 step 시간의 대부분이었다 — 스모크 실측 0.68 s/step)."""
    from scipy.optimize import linear_sum_assignment
    ns = [len(g["cls"]) for g in gts]
    if sum(ns) == 0:
        return [(np.zeros(0, int), np.zeros(0, int)) for _ in gts]
    cls_all = torch.cat([g["cls"] for g in gts]); box_all = torch.cat([g["box"][:, :2] for g in gts])
    p = o["logits"].sigmoid()
    pos = 0.25 * (1 - p) ** 2 * (-(p + 1e-8).log()); neg = 0.75 * p ** 2 * (-(1 - p + 1e-8).log())
    cc = (pos - neg)[:, :, cls_all]                                         # (B, Q, Ntot)
    cx = (o["xy"][:, :, None, :] - box_all[None, None]).abs().sum(-1)      # L1 = cdist p=1
    C = (COST_CLS * cc + COST_CTR * cx).cpu().numpy()
    if not np.isfinite(C).all():
        raise FloatingPointError("헝가리안 비용 비유한 — 원인 진단 필요")
    out, off = [], 0
    for bi, n in enumerate(ns):
        out.append(linear_sum_assignment(C[bi, :, off:off + n]) if n else (np.zeros(0, int), np.zeros(0, int)))
        off += n
    return out


def set_loss(outs, gts):
    """gts: 표본별 dict(텐서, 장치 위). 반환 (총 손실, 항목별 dict). 수정(2026-12-03): v4H set_loss 와 같은 식을 배치 단위로 벡터화
    (짝 지은 (표본, 쿼리, GT) 를 한 번에 모아 합산 — 합·정규화는 v4H 와 같다)."""
    tot, parts = 0.0, {}
    n_gt = max(sum(len(g["cls"]) for g in gts), 1)
    dev = outs[0]["logits"].device
    cat = {k: torch.cat([g[k] for g in gts]) for k in ("cls", "box", "vel", "r_c", "r_near", "disp", "disp_m")}
    offs = np.cumsum([0] + [len(g["cls"]) for g in gts])
    for o in outs:
        M = match_batch(o, gts)
        bi = np.concatenate([np.full(len(q), b) for b, (q, _) in enumerate(M)]).astype(np.int64)
        qi = np.concatenate([q for q, _ in M]).astype(np.int64)
        gi = np.concatenate([g_ + offs[b] for b, (_, g_) in enumerate(M)]).astype(np.int64)
        bi, qi, gi = [torch.as_tensor(x, device=dev) for x in (bi, qi, gi)]
        tgt = torch.zeros_like(o["logits"])
        acc = {k: o["logits"].new_zeros(()) for k in W}
        if len(qi):
            tgt[bi, qi, cat["cls"][gi]] = 1.0
            box = cat["box"][gi]
            acc["ctr"] = (o["xy"][bi, qi] - box[:, :2]).abs().sum()
            acc["z"] = (o["z"][bi, qi] - box[:, 2]).abs().sum()
            acc["size"] = (o["size"][bi, qi] - box[:, 3:6].clamp_min(0.05).log()).abs().sum()
            acc["yaw"] = (o["yaw"][bi, qi] - torch.stack([box[:, 6].sin(), box[:, 6].cos()], 1)).abs().sum()
            dd = o["dist"][bi, qi]
            ry = torch.stack([cat["r_c"][gi].clamp_min(0.1).log(), cat["r_near"][gi].clamp_min(0.1).log()], 1)
            acc["dist"] = laplace_nll(dd[:, :2], dd[:, 2:], ry).sum()
            vel = cat["vel"][gi]; vm = torch.isfinite(vel).all(1)
            if vm.any():
                sp = o["speed"][bi, qi][vm]; vv = vel[vm]
                u = box[vm, :2] / box[vm, :2].norm(dim=1, keepdim=True).clamp_min(1e-3)
                vy = torch.stack([vv[:, 0], vv[:, 1], vv.norm(dim=1), (vv * u).sum(1)], 1)
                acc["speed"] = laplace_nll(sp[:, :4], sp[:, 4:], vy).sum()
            dm = cat["disp_m"][gi]
            if dm.any():
                pd_ = o["disp"][bi, qi].view(-1, 3, 2)
                acc["disp"] = ((pd_ - cat["disp"][gi]).abs().sum(-1) * dm).sum()
        acc["cls"] = focal(o["logits"], tgt).sum()
        for k in W:
            v = acc[k] / n_gt
            parts[k] = parts.get(k, 0.0) + float(v.detach()) / len(outs)
            tot = tot + W[k] * v / len(outs)
    return tot, parts


# 아래 두 함수 = v4H 원본(표본 단위) — 벡터화 경로의 동치 검사용으로만 남긴다.
@torch.no_grad()
def match_ref(o, gt, b):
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


def set_loss_ref(outs, gts):
    """gts: 표본별 dict(텐서, 장치 위). 반환 (총 손실, 항목별 dict)."""
    tot, parts = 0.0, {}
    n_gt = max(sum(len(g["cls"]) for g in gts), 1)
    for o in outs:
        B, Q, C = o["logits"].shape
        tgt = torch.zeros_like(o["logits"])
        acc = {k: o["logits"].new_zeros(()) for k in W}
        for b, g in enumerate(gts):
            qi, gi = match_ref(o, g, b)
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
