# 신규(2026-12-02): Teacher-Splatted Selective Diffusion — NAVSIM·B2D 어댑터(docs/teacher_splatted_diffusion_20261202.md §4.1, §7).
#   plan_diffusion_teacher.py(nuScenes 선별이 쓰는 중 — 수정하지 않음)의 일반화 판. 식(§2)은 같고 두 가지만 넓혔다:
#   (1) 교사 물체 시간 전파: 장에 obj_knots (B, O, 4, 2)(교사 시각 0/1/2/3 s 위치, GGS teacher_gaussians 규약)가 있으면 경유점 시각 τ 에서
#       ggs_teacher.interp_obj_means(구간 선형, 3 s 뒤 외삽)로, 없으면 nuScenes 와 같이 obj_mean0 + obj_vel·τ.
#   (2) 경유점 시각 τ 를 앵커 군별로(§4.1 규칙): 시간 군('temp'/'speed', hz) τ_j = (j+1)/hz, 공간 군('spat', d) τ_j = s_j / v
#       (s_j = 잡음 평균 궤적의 누적 호 길이, v = 현재 자차 속력 field["ego_speed"]; v < 0.5 m/s 면 τ_j = (j+1)·0.5).
#       tau_groups = [(종류, 값, 앵커 수), ...] 는 계획 뱅크 anchor_types 순서(load_plan_anchors 연결 순서) 그대로.
#   자차 상자(Σ_ego) 크기는 ego_lw(데이터셋 plan_decoder.ego_size)로 받는다. teacher_mode="off" 면 부모 forward 그대로(비트 동일).
#   반사·방향·선택·에너지 보존은 plan_diffusion_teacher.teacher_eps 와 같은 식(시험: 상수 τ·속도 장에서 두 구현이 같은 값).
import torch

from mmcv.cnn.bricks.registry import PLUGIN_LAYERS

from ...common.gaussian_splat import polyline_splat, union_prob
from .plan_diffusion_map import MapAlignedPlanTruncatedDiffusion
from .diffusion import timestep_embedding

__all__ = ["TeacherSplattedPlanDiffusionExt", "teacher_eps_ext", "waypoint_tau"]

ALPHA_MAX = 0.99
STATIC_V = 0.5


def _chol_apply(a, b, c, z):
    l11 = a.sqrt()
    l21 = b / l11
    l22 = (c - l21 * l21).clamp_min(0.0).sqrt()
    return torch.stack([l11 * z[..., 0], l21 * z[..., 0] + l22 * z[..., 1]], -1)


def _interp(knots, tau):
    """knots (B,O,4,2) 시각 0/1/2/3 s, tau (B,N,T) → (B,N,T,O,2) 구간 선형, 3 s 뒤 2→3 s 기울기 외삽(ggs_teacher.interp_obj_means 와 같은 식)."""
    tt = torch.tensor((0.0, 1.0, 2.0, 3.0), device=knots.device, dtype=knots.dtype)
    idx = torch.bucketize(tau.clamp(0, 3.0), tt[1:-1].contiguous(), right=True).clamp(0, 2)          # (B,N,T)
    t0, t1 = tt[idx], tt[idx + 1]
    w = (tau - t0) / (t1 - t0)
    B = knots.shape[0]
    kb = knots.permute(0, 2, 1, 3)                                                                     # (B,4,O,2)
    bi = torch.arange(B, device=knots.device)[:, None, None].expand_as(idx)
    p0 = kb[bi, idx]; p1 = kb[bi, idx + 1]                                                             # (B,N,T,O,2)
    return p0 + w[..., None, None] * (p1 - p0)


def waypoint_tau(mean_m, groups, ego_speed):
    """mean_m (B,N,T,2) m, groups [(kind, val, n)], ego_speed (B,) → τ (B,N,T)."""
    B, N, T, _ = mean_m.shape
    out = []
    j = torch.arange(1, T + 1, device=mean_m.device, dtype=mean_m.dtype)
    k0 = 0
    for kind, val, n in groups:
        seg = mean_m[:, k0:k0 + n]
        if kind in ("temp", "speed"):
            hz = float(str(val).lower().replace("hz", ""))
            out.append((j / hz)[None, None].expand(B, n, T))
        elif kind == "spat":
            prev = torch.cat([torch.zeros_like(seg[:, :, :1]), seg[:, :, :-1]], 2)
            s = (seg - prev).norm(dim=-1).cumsum(-1)                                                    # (B,n,T)
            v = ego_speed.to(seg.dtype)[:, None, None]
            tau = torch.where(v >= STATIC_V, s / v.clamp_min(STATIC_V), (j * 0.5)[None, None].expand(B, n, T))
            out.append(tau)
        else:
            raise ValueError(f"앵커 군 종류 {kind}")
        k0 += n
    if k0 != N:
        raise RuntimeError(f"tau_groups 앵커 수 합 {k0} ≠ N {N}")
    return torch.cat(out, 1)


def teacher_eps_ext(z, mean_m, fld, r, r2, s1m, tau, aniso_cov, splat_sigma, fwd_axis, ego_lw, reflect=True, direction=True):
    """plan_diffusion_teacher.teacher_eps 와 같은 식, τ 는 (B,N,T) 경유점별. 반환 eps (정규화 공간), 진단."""
    B, N, T, _ = z.shape
    P = mean_m.reshape(B, -1, 2)
    zf = z.reshape(B, -1, 2).to(P.dtype)
    if direction and fld["line_pts"].shape[1] > 0:
        rho, J = polyline_splat(P, fld["line_pts"], fld["line_w"], splat_sigma)
        alpha = union_prob(rho, dim=-1)
        th = 0.5 * torch.atan2(2.0 * J[..., 0, 1], J[..., 0, 0] - J[..., 1, 1])
        u = torch.stack([torch.cos(th), torch.sin(th)], -1)
        a, b, c = aniso_cov(u)
        aniso = _chol_apply(a, b, c, zf)
        has = r.reshape(B, -1).to(alpha.dtype) < alpha
        eps = torch.where(has[..., None], aniso, zf)
    else:
        alpha = P.new_zeros(P.shape[:-1]); has = torch.zeros_like(alpha, dtype=torch.bool); eps = zf
    eps = eps.reshape(B, N, T, 2)
    occ = mean_m.new_zeros(mean_m.shape[:-1]); refl = torch.zeros_like(occ, dtype=torch.bool)
    if reflect and fld["obj_valid"].shape[1] > 0:
        d = eps * s1m
        x = mean_m + d
        if "obj_knots" in fld:
            mu = _interp(fld["obj_knots"], tau)                                                        # (B,N,T,O,2)
        else:
            mu = fld["obj_mean0"][:, None, None] + fld["obj_vel"][:, None, None] * tau[..., None, None]
        eye = torch.eye(2, device=x.device, dtype=x.dtype)
        cov = fld["obj_cov0"][:, None, None] + (fld["obj_grow"][:, None, None] * tau[..., None]).pow(2)[..., None, None] * eye
        m_prev = torch.cat([torch.zeros_like(mean_m[:, :, :1]), mean_m[:, :, :-1]], 2)
        d0 = x - m_prev
        nr = d0.norm(dim=-1, keepdim=True)
        fb = torch.zeros(2, device=x.device, dtype=x.dtype); fb[fwd_axis] = 1.0
        hd = torch.where(nr > 0.1, d0 / nr.clamp_min(1e-6), fb.expand_as(d0))
        v = torch.stack([-hd[..., 1], hd[..., 0]], -1)
        el, ew = ego_lw
        ce = (el ** 2 / 12.0) * hd[..., :, None] * hd[..., None, :] + (ew ** 2 / 12.0) * v[..., :, None] * v[..., None, :]
        C = cov + ce[:, :, :, None]
        dd_ = x[:, :, :, None, :] - mu
        a_, b_, c_ = C[..., 0, 0], C[..., 0, 1], C[..., 1, 1]
        det = (a_ * c_ - b_ * b_).clamp_min(1e-9)
        q = (c_ * dd_[..., 0] ** 2 - 2 * b_ * dd_[..., 0] * dd_[..., 1] + a_ * dd_[..., 1] ** 2) / det
        w = (fld["obj_op"][:, None, None] * torch.exp(-0.5 * q)).clamp(max=ALPHA_MAX) * fld["obj_valid"][:, None, None].to(x.dtype)
        A = 1.0 - torch.prod(1.0 - w, -1)
        g = mu - mean_m[:, :, :, None]
        g = g / g.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        nv = (w[..., None] * g).sum(-2)
        nn_ = nv.norm(dim=-1, keepdim=True)
        nh = nv / nn_.clamp_min(1e-12)
        dn = (d * nh).sum(-1)
        refl = (r2 < A) & (dn > 0) & (nn_[..., 0] > 1e-9)
        d = torch.where(refl[..., None], d - 2.0 * dn[..., None] * nh, d)
        eps = d / s1m
        occ = A
    return eps.to(z.dtype), dict(aligned=has.reshape(B, N, T), reflected=refl, alpha=alpha.reshape(B, N, T), occ=occ)


@PLUGIN_LAYERS.register_module()
class TeacherSplattedPlanDiffusionExt(MapAlignedPlanTruncatedDiffusion):
    def __init__(self, *args, teacher_mode="off", tau_groups=None, ego_lw=(4.084, 1.85), teacher_reflect=True, teacher_direction=True, **kwargs):
        super().__init__(*args, **kwargs)
        self._init_teacher(teacher_mode, tau_groups, ego_lw, teacher_reflect, teacher_direction)

    def _init_teacher(self, teacher_mode, tau_groups, ego_lw, teacher_reflect=True, teacher_direction=True):
        assert teacher_mode in ("off", "teacher"), teacher_mode
        self.teacher_mode = teacher_mode
        self.tau_groups = list(tau_groups) if tau_groups is not None else None
        self.ego_lw = (float(ego_lw[0]), float(ego_lw[1]))
        self.teacher_reflect = bool(teacher_reflect); self.teacher_direction = bool(teacher_direction)
        self.teacher_field = None; self.teacher_diag = None; self._r2_cache = {}

    @classmethod
    def convert(cls, mod, teacher_mode="off", tau_groups=None, ego_lw=(4.084, 1.85), teacher_reflect=True, teacher_direction=True):
        assert type(mod) is MapAlignedPlanTruncatedDiffusion, type(mod)
        mod.__class__ = cls
        mod._init_teacher(teacher_mode, tau_groups, ego_lw, teacher_reflect, teacher_direction)
        return mod

    def set_teacher_field(self, fld):
        self.teacher_field = fld

    def forward(self, anchor, map_memory=None):
        if self.teacher_mode == "off":
            return super().forward(anchor, map_memory)
        if self.teacher_field is None or self.tau_groups is None:
            raise RuntimeError("teacher 모드인데 교사 장 또는 tau_groups 없음 — 조용히 부모로 바꾸지 않음")
        B, N, D = anchor.shape
        T = self.ego_fut_ts
        a = (anchor.reshape(B, N, T, 2) - self.norm_offset) / self.norm_scale
        if self.training:
            t = self._sample_t(B, anchor.device)
            z = torch.randn_like(a); r = torch.rand(a.shape[:-1], device=anchor.device, dtype=a.dtype)
            r2 = torch.rand(a.shape[:-1], device=anchor.device, dtype=a.dtype)
        else:
            t = torch.full((B,), self.infer_t, device=anchor.device, dtype=torch.long)
            shp = (1,) + tuple(a.shape[1:]) if self.infer_noise_broadcast else tuple(a.shape)
            nk = (shp, a.dtype, anchor.device, self.infer_seed)
            if nk not in self._infer_noise_cache:
                g = torch.Generator(device=anchor.device); g.manual_seed(self.infer_seed)
                z0 = torch.randn(shp, generator=g, device=anchor.device, dtype=a.dtype)
                gr = torch.Generator(device=anchor.device); gr.manual_seed(self.infer_seed + 1)
                self._infer_noise_cache[nk] = (z0, torch.rand(shp[:-1], generator=gr, device=anchor.device, dtype=a.dtype))
            if nk not in self._r2_cache:
                g2 = torch.Generator(device=anchor.device); g2.manual_seed(self.infer_seed + 2)
                self._r2_cache[nk] = torch.rand(shp[:-1], generator=g2, device=anchor.device, dtype=a.dtype)
            z, r = self._infer_noise_cache[nk]; r2 = self._r2_cache[nk]
            if self.infer_noise_broadcast:
                z, r, r2 = z.expand(a.shape), r.expand(a.shape[:-1]), r2.expand(a.shape[:-1])
        sa = self.sqrt_ab[t].view(B, 1, 1, 1)
        s1 = self.sqrt_1mab[t].view(B, 1, 1, 1)
        mean_n = sa * a
        mean_m = mean_n * self.norm_scale + self.norm_offset
        fld = {k: (v.float() if v.dtype.is_floating_point else v) for k, v in self.teacher_field.items()}
        with torch.no_grad():
            mm = mean_m.detach().float()
            tau = waypoint_tau(mm, self.tau_groups, fld["ego_speed"])
            s1m = s1.float() * self.norm_scale.float()
            eps, diag = teacher_eps_ext(z.float(), mm, fld, r.float(), r2.float(), s1m, tau, self._aniso_cov, self.splat_sigma,
                                        self.forward_axis, self.ego_lw, reflect=self.teacher_reflect, direction=self.teacher_direction)
        self.teacher_diag = {k: v.detach() for k, v in diag.items()}
        x_t = (mean_n + s1 * eps.to(mean_n.dtype)) * self.norm_scale + self.norm_offset
        if self.clip_to_boundary and map_memory is not None:
            with torch.no_grad():
                if self.noise_mode == "splat":
                    clip = self._soft_boundary(mean_m.detach().float(), x_t.detach().float(), map_memory)
                else:
                    clip = self._clip_boundary(mean_m.detach().float(), x_t.detach().float(), map_memory)
            if clip is not None:
                f, crossed = clip
                clipped = mean_m + f[..., None].to(x_t.dtype) * (x_t - mean_m)
                x_t = torch.where(crossed[..., None], clipped, x_t)
        x_t = x_t.reshape(B, N, D)
        t_emb = self.t_mlp(timestep_embedding(t, self.embed_dims)).unsqueeze(1)
        return x_t, t_emb
