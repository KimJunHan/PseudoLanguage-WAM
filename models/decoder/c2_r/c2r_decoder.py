# 수정(2026-12-03 19시대): 사용자 결정 "C2 = 교사 기하 + 카메라 영상 패치 → Gaussian → MeanFlow 미래 장면 예측·보정 → 인지·궤적" — C2-R 축소판(되먹임 ① 만).
#   새 파일(부모 디코더 무수정, 상속). 설계 docs/c2_redesign_20261203.md, 사전 등록 docs/c2_r_prereg_20261203.md.
#   ① 패치 Gaussian: FPN stride-16 특징(6 캠 × H×W 패치) → 깊이 48 칸(1–60 m 로그) 분포·불투명도·크기·특징 32.
#      교사 기하(ggs_field.teacher_field, 보정 Gaussian 물체 8 + 지도 12 칸, 20 m 밖은 감쇠)를 BEV 점유로 렌더해 각 패치·깊이 칸의
#      3 차원 점 위치에서 표본 → 깊이 로짓 사전(게이트 0 초기화). 깊이 상위 4 칸만 점으로 BEV(128×128, 0.8 m)에 3×3 Gaussian 발자국으로 스플랫.
#      보조 손실: BEV 점유 vs GT 현재 물체 상자 점유 BCE.
#   ② MeanFlow 1 스텝(JVP 항등식, 시각 임베딩 배율 1): 조건 = 현재 장면 S_t → 생성 = 미래 물체 점유 0.5/1/2 s(3 채널, [−1, 1]).
#      학습 표적 = GT 현재 상자 + gt_agent_fut_trajs 누적 변위(미래 마스크 없는 물체는 그 시점에서 뺌, 방위 유지).
#      (수정 18:3x 스모크: 처음 설계한 '직전 프레임 → 현재' 표적은 1 단계 학습 표본이 무작위 순서라 직전 프레임이 없어 학습되지 않았다 → 현재 → 미래로 바꿈.)
#   ③ 되먹임 ①: 키 K = conv([S_t, Ŝ_fut]) (Ŝ = ε = 0 에서 1 스텝, 결정적). det/map 앵커 인코더 출력(질의 위치 임베딩)에
#      MLP(K 의 앵커 위치 표본) 를 더한다(마지막 층 0 초기화 → 시작 = 기준 모델과 같은 출력; C2-LS 와 같은 주입 자리).
#   평가 때 환경변수 C2R_FLOG 가 있으면(순차 추론) 표본마다 0.5 s 미래 장면 오차를 jsonl 로 남긴다(관문 F):
#      직전 프레임의 0.5 s 예측 Ŝ_{+0.5|t−1} 과 직전 프레임 현재 장면 S_{t−1} 을 자차 운동으로 현재 프레임에 옮겨 GT 현재 점유와 1 − soft IoU 비교(기준 = S_{t−1} 복사).
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from mmdet.models import HEADS

from ..denoising.decoder_dn import SparseOneDecoderDN

__all__ = ["SparseOneDecoderDNC2R"]

_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "..", ".."))
NB, RES, X0 = 128, 0.8, -51.2          # BEV 128×128, 0.8 m, x·y ∈ [−51.2, 51.2)
D_BINS = np.exp(np.linspace(np.log(1.0), np.log(60.0), 48)).astype(np.float32)
TOPK = 4
CF = 32
S0SQ = 0.25


def _temb(x, d=64):
    f = torch.exp(torch.arange(d // 2, device=x.device, dtype=torch.float32) * (-np.log(1000.0) / (d // 2)))
    a = x[:, None] * f[None]
    return torch.cat([a.sin(), a.cos()], 1)


def _grid(dev):
    c = X0 + RES * (torch.arange(NB, device=dev, dtype=torch.float32) + 0.5)
    gy, gx = torch.meshgrid(c, c, indexing="ij")
    return torch.stack([gx, gy], -1).reshape(-1, 2)


def _render_gauss(mu, icov, alpha):
    """mu (B,N,2), icov (B,N,3)=[a,b,c] 역공분산, alpha (B,N) → 점유 (B,1,NB,NB). N 이 작은 경우(GT 상자·교사 칸)용 조밀 렌더."""
    g = _grid(mu.device)
    d = g[None, None] - mu[:, :, None]
    q = icov[..., 0, None] * d[..., 0] ** 2 + 2 * icov[..., 1, None] * d[..., 0] * d[..., 1] + icov[..., 2, None] * d[..., 1] ** 2
    w = (alpha[..., None] * torch.exp(-0.5 * q)).clamp(max=1 - 1e-4)
    return (1 - torch.exp(torch.log1p(-w).sum(1))).reshape(mu.shape[0], 1, NB, NB)


def _box_icov(L, W, c, s):
    a = L ** 2 / 8 + S0SQ; b = W ** 2 / 8 + S0SQ
    xx = a * c * c + b * s * s; yy = a * s * s + b * c * c; xy = (a - b) * c * s
    det = (xx * yy - xy * xy).clamp_min(1e-6)
    return torch.stack([yy / det, -xy / det, xx / det], -1)


def _sample(F, xy):
    """F (B,C,NB,NB), xy (B,M,2) 미터 → (B,M,C)."""
    g = (xy - X0) / (NB * RES) * 2 - 1
    v = Fn.grid_sample(F, g[:, :, None, :], mode="bilinear", padding_mode="zeros", align_corners=False)
    return v[..., 0].permute(0, 2, 1)


def _soft_iou_err(p, g):
    inter = torch.minimum(p, g).sum((1, 2, 3)); uni = torch.maximum(p, g).sum((1, 2, 3))
    return torch.where(uni > 0, 1 - inter / uni.clamp_min(1e-6), torch.zeros_like(uni))


class _Block(nn.Module):
    def __init__(s, w, e):
        super().__init__()
        s.n1, s.c1, s.n2, s.c2 = nn.GroupNorm(16, w), nn.Conv2d(w, w, 3, padding=1), nn.GroupNorm(16, w), nn.Conv2d(w, w, 3, padding=2, dilation=2)
        s.film = nn.Linear(e, 2 * w)

    def forward(s, x, e):
        g, b = s.film(e)[..., None, None].chunk(2, 1)
        h = s.c1(Fn.silu(s.n1(x)))
        return x + s.c2(Fn.silu(s.n2(h) * (1 + g) + b))


class _MF(nn.Module):
    """u(z, r, t | c): z = 미래 점유 3 채널, c = 장면 (1+CF) 채널, 64×64 로 내려 계산 후 128 로 올림."""
    def __init__(s, w=64, nb=4):
        super().__init__()
        C = 1 + CF
        s.inp = nn.Conv2d(3 + C, w, 3, stride=2, padding=1)
        s.emb = nn.Sequential(nn.Linear(128, 256), nn.SiLU(), nn.Linear(256, 256))
        s.blocks = nn.ModuleList([_Block(w, 256) for _ in range(nb)])
        s.out = nn.Sequential(nn.GroupNorm(16, w), nn.SiLU(), nn.ConvTranspose2d(w, 3, 4, stride=2, padding=1))
        nn.init.zeros_(s.out[-1].weight); nn.init.zeros_(s.out[-1].bias)

    def forward(s, z, r, t, c):
        e = s.emb(torch.cat([_temb(r), _temb(t - r)], 1))
        h = s.inp(torch.cat([z, c], 1))
        for b in s.blocks:
            h = b(h, e)
        return s.out(h)


@HEADS.register_module()
class SparseOneDecoderDNC2R(SparseOneDecoderDN):
    def __init__(self, c2r=None, **kwargs):
        super().__init__(**kwargs)
        cfg = dict(c2r or {})
        self.c2r_level = int(cfg.get("level", 2))
        self.c2r_geom = cfg.get("geom", "data/nuscenes/laq_cache/geom/teacher_geom_calib_20261201.npz")
        self.c2r_calib = cfg.get("calib", "results/ggs_nusc_20261201/calib_teacher_geom_nusc.json")
        self.c2r_w = dict(occ=float(cfg.get("w_occ", 1.0)), mf=float(cfg.get("w_mf", 1.0)))
        if not ("det" in self.query_select and "map" in self.query_select):
            raise ValueError("det·map 쿼리 필요")
        self.g_head = nn.Sequential(nn.Conv2d(256, 256, 3, padding=1), nn.GroupNorm(32, 256), nn.SiLU(),
                                    nn.Conv2d(256, len(D_BINS) + 1 + 1 + CF, 1))
        self.g_tprior = nn.Parameter(torch.zeros(1))        # 교사 깊이 사전 세기(0 초기화)
        self.register_buffer("d_bins", torch.as_tensor(D_BINS), persistent=False)
        self.mf = _MF()
        self.k_conv = nn.Sequential(nn.Conv2d(1 + CF + 3, 64, 3, padding=1), nn.GroupNorm(16, 64), nn.SiLU(), nn.Conv2d(64, 64, 3, padding=1))
        self.k_det = nn.Sequential(nn.Linear(64, 128), nn.ReLU(inplace=True), nn.Linear(128, 256))
        self.k_map = nn.Sequential(nn.Linear(128, 128), nn.ReLU(inplace=True), nn.Linear(128, 256))
        for m in (self.k_det, self.k_map):
            nn.init.zeros_(m[-1].weight); nn.init.zeros_(m[-1].bias)
        self._t_index = None; self._t_np = None
        self._key = None
        self._c2r_loss = None
        self._prev = {}                                       # bank_idx → dict(S, T_global, ts, scene)
        self.det_anchor_encoder.register_forward_hook(self._hook_det)
        self.map_anchor_encoder.register_forward_hook(self._hook_map)

    # ---------- 교사 장(깊이 사전용 BEV 점유)
    def _teacher_occ(self, tokens, dev):
        if self._t_index is None:
            p = os.path.join(_ROOT, "tools", "nusc_ggs_rerank")
            if p not in sys.path:
                sys.path.insert(0, p)
            import ggs_field as GF
            g = np.load(os.path.join(_ROOT, self.c2r_geom))
            toks = [str(t) for t in g["tokens"]]
            f = GF.teacher_field(toks, os.path.join(_ROOT, self.c2r_geom), os.path.join(_ROOT, self.c2r_calib))
            cov = f["cov0"].astype(np.float64)
            a, b, c = cov[..., 0, 0], cov[..., 0, 1], cov[..., 1, 1]
            det = np.maximum(a * c - b * b, 1e-9)
            r = np.linalg.norm(f["mean0"], axis=-1)
            gate = np.exp(-np.maximum(r - 20.0, 0.0) / 10.0)          # 20 m 밖 감쇠(교사 기하 측정 근거)
            self._t_np = dict(mu=f["mean0"].astype(np.float32), icov=np.stack([c / det, -b / det, a / det], -1).astype(np.float32),
                              op=(np.where(f["valid"], f["op"], 0.0) * gate).astype(np.float32))
            self._t_index = {t: i for i, t in enumerate(toks)}
        rows = []
        for t in tokens:
            if t not in self._t_index:
                raise KeyError(f"교사 기하 없음: {t}")        # 대체 없음
            rows.append(self._t_index[t])
        rows = np.asarray(rows)
        T = {k: torch.as_tensor(v[rows], device=dev) for k, v in self._t_np.items()}
        return _render_gauss(T["mu"], T["icov"], T["op"])

    # ---------- 패치 Gaussian → BEV 장면
    def _scene(self, feature_maps, metas, tokens):
        from ....ops import feature_maps_format
        fm = feature_maps_format(feature_maps, inverse=True) if not isinstance(feature_maps[0], torch.Tensor) or feature_maps[0].dim() == 3 else feature_maps
        if isinstance(fm[0], (list, tuple)):                 # 역변환 결과 = 카메라 묶음별 [척도별 (B, N, C, h, w)]
            if len(fm) != 1:
                raise RuntimeError(f"C2-R: 카메라 묶음 {len(fm)} 개(1 개만 지원)")
            fm = fm[0]
        x = fm[self.c2r_level].float()                       # (B, N, C, h, w)
        if x.dim() != 5:
            raise RuntimeError(f"C2-R: 특징 모양 {tuple(x.shape)}")
        B, N, C, h, w = x.shape
        o = self.g_head(x.flatten(0, 1)).reshape(B, N, -1, h, w)
        nd = len(D_BINS)
        dlog, olog, slog, feat = o[:, :, :nd], o[:, :, nd], o[:, :, nd + 1], o[:, :, nd + 2:]
        P = metas["projection_mat"].float()                   # (B, N, 4, 4) 라이다 → 영상 픽셀
        wh = metas["image_wh"].float()                        # (B, N, 2)
        us = (torch.arange(w, device=x.device, dtype=torch.float32) + 0.5) / w
        vs = (torch.arange(h, device=x.device, dtype=torch.float32) + 0.5) / h
        vv, uu = torch.meshgrid(vs, us, indexing="ij")
        u = uu[None, None] * wh[..., 0, None, None]; v = vv[None, None] * wh[..., 1, None, None]          # (B,N,h,w)
        d = self.d_bins.view(1, 1, nd, 1, 1)
        pix = torch.stack([u[:, :, None] * d, v[:, :, None] * d, d.expand(B, N, nd, h, w), torch.ones(B, N, nd, h, w, device=x.device)], -1)
        Pinv = torch.linalg.inv(P)
        pts = torch.einsum("bnij,bndhwj->bndhwi", Pinv, pix)[..., :3]                                     # (B,N,D,h,w,3)
        tocc = self._teacher_occ(tokens, x.device)                                                         # (B,1,NB,NB)
        tp = _sample(tocc, pts[..., :2].reshape(B, -1, 2)).reshape(B, N, nd, h, w)
        prob = torch.softmax(dlog + torch.tanh(self.g_tprior) * 4.0 * tp, 2)
        pk, ik = prob.topk(TOPK, dim=2)                                                                    # (B,N,K,h,w)
        xy = torch.gather(pts[..., :2], 2, ik[..., None].expand(-1, -1, -1, -1, -1, 2))                   # (B,N,K,h,w,2)
        alpha = pk * torch.sigmoid(olog)[:, :, None]
        sig = Fn.softplus(slog)[:, :, None].expand_as(pk) * 0.5 + 0.3
        f = feat.unsqueeze(2).expand(B, N, TOPK, CF, h, w)
        xy = xy.reshape(B, -1, 2); alpha = alpha.reshape(B, -1); sig = sig.reshape(B, -1)
        f = f.permute(0, 1, 2, 4, 5, 3).reshape(B, -1, CF)
        return self._splat(xy, alpha, sig, f)

    def _splat(self, xy, alpha, sig, f):
        """점 Gaussian 을 3×3 이웃 칸에 흩뿌림(scatter_add) → 점유 1 − exp(−Σw), 특징 = Σ w f / (Σ w + 1e−3)."""
        B, M, _ = xy.shape
        cxy = (xy - X0) / RES - 0.5
        base = torch.floor(cxy).long()
        occ = xy.new_zeros(B, NB * NB); fe = xy.new_zeros(B, NB * NB, CF)
        for dx in (-1, 0, 1, 2):
            for dy in (-1, 0, 1, 2):
                ix = base[..., 0] + dx; iy = base[..., 1] + dy
                ok = (ix >= 0) & (ix < NB) & (iy >= 0) & (iy < NB)
                cx = X0 + RES * (ix.float() + 0.5); cy = X0 + RES * (iy.float() + 0.5)
                wgt = alpha * torch.exp(-0.5 * ((cx - xy[..., 0]) ** 2 + (cy - xy[..., 1]) ** 2) / sig ** 2) * ok
                idx = (iy.clamp(0, NB - 1) * NB + ix.clamp(0, NB - 1))
                occ = occ.scatter_add(1, idx, wgt)
                fe = fe.scatter_add(1, idx[..., None].expand(-1, -1, CF), wgt[..., None] * f)
        fe = fe / (occ[..., None] + 1e-3)
        o = 1 - torch.exp(-occ)
        return torch.cat([o.reshape(B, 1, NB, NB), fe.permute(0, 2, 1).reshape(B, CF, NB, NB)], 1)

    # ---------- 직전 장면을 현재 프레임으로
    def _warp_prev(self, S, metas, bank_idx):
        """평가 관문 F 전용: S = (B, 2, NB, NB) [현재 점유, 0.5 s 예측 점유] → 직전 프레임 것을 현재 프레임으로 옮김."""
        im = metas["img_metas"]; B = S.shape[0]
        st = self._prev.get(bank_idx)
        prev = torch.zeros_like(S); valid = torch.zeros(B, device=S.device)
        if st is not None and st["S"].shape[0] == B:
            Ts = []
            for i in range(B):
                ok = (st["scene"][i] == im[i]["scene_token"]) and 0.3 <= float(im[i]["timestamp"]) - st["ts"][i] <= 0.7   # 0.5 s 다음 프레임만
                valid[i] = float(ok)
                Ts.append(np.linalg.inv(im[i]["T_global_inv"] @ st["Tg"][i]) if ok else np.eye(4))   # 현재 → 직전 프레임
            T = torch.as_tensor(np.stack(Ts), device=S.device, dtype=torch.float32)
            g = _grid(S.device)                                                                        # 현재 프레임 칸 중심
            p = torch.einsum("bij,pj->bpi", T[:, :2, :2], g) + T[:, None, :2, 3]
            gg = ((p - X0) / (NB * RES) * 2 - 1).reshape(B, NB, NB, 2)
            prev = Fn.grid_sample(st["S"], gg, mode="bilinear", padding_mode="zeros", align_corners=False) * valid[:, None, None, None]
        if os.environ.get("C2R_DEBUG"):
            print(f"[C2R] bank {bank_idx} run_step {self.run_step} prev {None if st is None else (st['scene'], st['ts'])} "
                  f"cur {[(m['scene_token'], float(m['timestamp'])) for m in im]} valid {valid.tolist()}", flush=True)
        self._prev[bank_idx] = dict(S=S.detach(), Tg=[m["T_global"] for m in im], ts=[float(m["timestamp"]) for m in im],
                                    scene=[m["scene_token"] for m in im])
        return prev, valid

    def _gt_occ(self, metas, dev):
        bx = metas.get("gt_bboxes_3d")
        if bx is None:
            return None
        out = []
        for b in bx:
            b = (b.tensor if hasattr(b, "tensor") else b).to(dev).float()
            if b.shape[0] == 0:
                out.append(torch.zeros(1, 1, NB, NB, device=dev)); continue
            ic = _box_icov(b[:, 3], b[:, 4], torch.cos(b[:, 6]), torch.sin(b[:, 6]))
            out.append(_render_gauss(b[None, :, :2], ic[None], torch.ones(1, b.shape[0], device=dev)))
        return torch.cat(out, 0)

    def _gt_fut_occ(self, metas, dev):
        """GT 미래 점유 (B, 3, NB, NB): 0.5/1/2 s = gt_agent_fut_trajs 누적 변위 색인 0/1/3, 마스크 0 이면 그 시점에서 뺌."""
        out = []
        for b, f, m in zip(metas["gt_bboxes_3d"], metas["gt_agent_fut_trajs"], metas["gt_agent_fut_masks"]):
            b = (b.tensor if hasattr(b, "tensor") else b).to(dev).float(); f = f.to(dev).float(); m = m.to(dev).float()
            if b.shape[0] != f.shape[0] or b.shape[0] != m.shape[0]:
                raise RuntimeError("gt_agent_fut_* 와 gt_bboxes_3d 물체 수 다름")
            if b.shape[0] == 0:
                out.append(torch.zeros(1, 3, NB, NB, device=dev)); continue
            cum = f.cumsum(1)
            ic = _box_icov(b[:, 3], b[:, 4], torch.cos(b[:, 6]), torch.sin(b[:, 6]))
            ch = []
            for k in (0, 1, 3):
                mu = b[:, :2] + cum[:, k]
                ch.append(_render_gauss(mu[None], ic[None], m[None, :, k]))
            out.append(torch.cat(ch, 1))
        return torch.cat(out, 0)

    # ---------- 주입
    def _hook_det(self, module, inputs, output):
        if self._key is None:
            return output
        xy = inputs[0][..., :2].detach().float()
        return output + self.k_det(_sample(self._key, xy)).to(output.dtype)

    def _hook_map(self, module, inputs, output):
        if self._key is None:
            return output
        anc = inputs[0]; B, Q = anc.shape[:2]
        pts = anc.detach().float().reshape(B, Q, -1, 2); P = pts.shape[2]
        k = _sample(self._key, pts.reshape(B, Q * P, 2)).reshape(B, Q, P, -1)
        emb, rest = output
        return emb + self.k_map(torch.cat([k.mean(2), k.max(2).values], -1)).to(emb.dtype), rest

    def forward(self, img, feature_maps, metas):
        im = metas.get("img_metas") if isinstance(metas, dict) else None
        if not isinstance(im, (list, tuple)) or not all(isinstance(m, dict) and "token" in m and "scene_token" in m for m in im):
            raise RuntimeError("SparseOneDecoderDNC2R: img_metas[*]['token','scene_token'] 필요")
        fm = [feature_maps] if isinstance(feature_maps, torch.Tensor) else feature_maps
        if not self.is_init_bank_list:                        # 부모 forward 와 같은 초기화(bank_length 가 여기서 생김; 두 번 불러도 한 번만)
            self.init_instance_bank_list()
        bank_idx = self.run_step % self.bank_length
        with torch.autocast("cuda", enabled=False):
            S = self._scene(fm, metas, [m["token"] for m in im])                     # (B, 1+CF, NB, NB)
            B = S.shape[0]
            zero = torch.zeros(B, device=S.device); one = torch.ones(B, device=S.device)
            Sh = ((-self.mf(torch.zeros(B, 3, NB, NB, device=S.device), zero, one, S)) + 1) / 2   # ε = 0 에서 1 스텝 → 점유 [0, 1]
            Sh = Sh.clamp(0, 1)
            self._key = self.k_conv(torch.cat([S, Sh], 1))
            loss = {}
            if self.training:
                gt = self._gt_occ(metas, S.device)
                loss["c2r_loss_occ"] = self.c2r_w["occ"] * Fn.binary_cross_entropy(S[:, :1].clamp(1e-4, 1 - 1e-4), gt)
                x0 = self._gt_fut_occ(metas, S.device) * 2 - 1; x1 = torch.randn_like(x0)
                t = torch.rand(B, device=S.device); r = torch.rand(B, device=S.device)
                t, r = torch.maximum(t, r), torch.minimum(t, r)
                r = torch.where(torch.rand(B, device=S.device) < 0.75, t, r)
                z = (1 - t)[:, None, None, None] * x0 + t[:, None, None, None] * x1
                vel = x1 - x0
                u, dudt = torch.func.jvp(lambda z_, r_, t_: self.mf(z_, r_, t_, S), (z, r, t), (vel, torch.zeros_like(r), torch.ones_like(t)))
                tgt = (vel - (t - r)[:, None, None, None] * dudt).detach()
                err = ((u - tgt) ** 2).mean((1, 2, 3))
                wgt = 1.0 / (err.detach() + 1e-3) ** 0.5
                loss["c2r_loss_mf"] = self.c2r_w["mf"] * (wgt * err).mean()
                for k, v in loss.items():
                    if not torch.isfinite(v):
                        raise RuntimeError(f"C2-R 비유한 손실 {k}")              # 건너뛰지 않는다
            elif os.environ.get("C2R_FLOG"):
                prev, valid = self._warp_prev(torch.cat([S[:, :1], Sh[:, :1]], 1).detach(), metas, bank_idx)
                gt = self._gt_occ(metas, S.device)
                if gt is not None:
                    e_mf = _soft_iou_err(prev[:, 1:2], gt); e_cp = _soft_iou_err(prev[:, :1], gt); e_cur = _soft_iou_err(S[:, :1], gt)
                    with open(os.environ["C2R_FLOG"], "a") as fh:
                        for i in range(B):
                            fh.write(json.dumps(dict(token=im[i]["token"], scene=im[i]["scene_token"], valid=float(valid[i]),
                                                     e_mf=float(e_mf[i]), e_copy_prev=float(e_cp[i]), e_cur=float(e_cur[i]))) + "\n")
        self._c2r_loss = loss
        try:
            return super().forward(img, feature_maps, metas)
        finally:
            self._key = None

    def loss(self, det_output, map_output, ego_output, plan_output, motion_output, data):
        losses = super().loss(det_output, map_output, ego_output, plan_output, motion_output, data)
        if self.training:
            if not self._c2r_loss:
                raise RuntimeError("C2-R: 학습인데 C2-R 손실이 없다")
            losses.update(self._c2r_loss)
        return losses
