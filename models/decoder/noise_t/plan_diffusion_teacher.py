# 신규(2026-12-02): 사용자 승인(12-02 17:3x) "Teacher-Splatted Selective Diffusion" — 생성형 Gaussian splatting(GGS)을 C2 선택적 Gaussian 확산에 합친다.
#   설계·사전 등록 docs/teacher_splatted_diffusion_20261202.md. 기존 소스는 고치지 않는다(이 파일은 새 하위 클래스만 정의).
#   기존 config 는 이 파일을 import 하지 않으므로 모든 기존 실행은 비트 동일하다.
#
#   [L1 — 순방향 잡음만 바꾼다(재학습 없음)]
#   부모 MapAlignedPlanTruncatedDiffusion 은 경유점마다 "학생 직전 프레임 예측 지도"로 잡음 타원 방향(차선 접선)과 선택(점수 c 확률)을 정한다.
#   이 클래스는 teacher_mode="teacher" 일 때 그 둘을 **교사(Qwen2-VL-2B) Gaussian 장**으로 정한다:
#     (a) 방향·선택: 교사 지도 답(전방 0/10/20 m 단면 × div_l, div_r, bnd_l, bnd_r 횡거리)을 이어 만든 선분들(teacher_field["line_pts"],
#         가중치 = 교사 지도 Gaussian 불투명도 line_w)을 공용 polyline_splat(models/common/gaussian_splat.py 식 (4), σ⊥ = search_radius/2,
#         부모 noise_mode="splat" 과 같은 값)으로 펼쳐, 경유점 평균점 m 에서 α_T(m) = 1 − Π(1 − ρ_l) 를 "교사 지도를 믿을 확률",
#         구조 텐서 주고유벡터 ū 를 교사 차선 방향으로 쓴다. 확률 α_T 로 ū 회전 타원(부모 _aniso_cov 와 같은 29/13 m 크기), 아니면 eps = z.
#     (b) 교사 점유 반사: 교사 물체 Gaussian(teacher_field["obj_*"]: 위치 = 보정 교사 좌표, 공분산 = 교사 상자 + 교사 거리 오차/확신도 + 미래 성장,
#         불투명도 = 교사 확신도, 시간 전파 = 교사 텍스트 속도)을 경유점 시각 τ_j 에 놓고, 잡음 뒤 점 x = m + d 의 교사 점유
#         A_T(x) = 1 − Π_k(1 − w_k(x)), w_k = min(α_k exp(−½ (x−μ_k)ᵀ(Σ_k + Σ_ego)⁻¹(x−μ_k)), 0.99) 를 렌더(GGS/3DGS 식 4 의 알파 합성 누적 불투명도)한다.
#         확률 A_T(x) 로, 변위 d 가 교사 점유 쪽(n̂ = Σ_k w_k (μ_k − m)/|μ_k − m| 정규화)을 향하면(d·n̂ > 0) d ← d − 2(d·n̂)n̂ 로 반사한다.
#         반사는 |d| 를 정확히 보존한다 → 표본마다 잡음 에너지(m 좌표 |d|²)가 같고, 기대 에너지 E|d|² 도 부모(등방·차선 회전 모두
#         m 좌표 trace s_x² + s_y² 로 같다)와 같다. 새 조정값 없음(불투명도·공분산은 교사 장이, 0.99 는 3DGS 관례·ggs_field 와 같은 값).
#     (c) 학생 지도 경계 자르기(clip_to_boundary)는 모든 군에서 부모와 같다(학생 지도가 있을 때) → 군 차이 = 교사 장뿐.
#     teacher_mode="off"(기본) 면 forward 가 부모 forward 그대로다(비트 동일, 시험 T1).
#     교사 장이 비어 있으면(선분 가중 0·물체 무효) eps = z 이고 반사 없음(= 지도 없는 부모와 같은 등방 잡음).
#   [교사 장 주입] 추론 하네스가 프레임마다 set_teacher_field(dict) 로 넣는다(배치 B 텐서; tools/teacher_splat_diff/field.py 가 만든다).
#     L2(디노이저 조건)는 이 문서 §6 — L1 이 train 에서 신호를 보일 때만 만든다.
#   [난수] z, r 은 부모와 같은 생성기·캐시(시드 infer_seed, infer_seed+1). 반사용 r2 는 별도 생성기(infer_seed + 2) — z·r 값 불변.
#   [시각] 경유점 j 의 시각 τ_j = (j+1)·wp_dt (nuScenes temp 2hz → 0.5 s). 시간 앵커 전용(공간 앵커 군은 wp_times 로 따로 넘겨야 함).
import torch

from mmcv.cnn.bricks.registry import PLUGIN_LAYERS

from ...common.gaussian_splat import polyline_splat, union_prob
from .plan_diffusion_map import MapAlignedPlanTruncatedDiffusion
from .diffusion import timestep_embedding

__all__ = ["TeacherSplattedPlanDiffusion", "teacher_eps", "teacher_occupancy"]

ALPHA_MAX = 0.99
EGO_L, EGO_W = 4.084, 1.85      # tools/eval_nusc_planning.py 자차 상자(ggs_field 와 같음)


def _chol_apply(a, b, c, z):
    l11 = a.sqrt()
    l21 = b / l11
    l22 = (c - l21 * l21).clamp_min(0.0).sqrt()
    return torch.stack([l11 * z[..., 0], l21 * z[..., 0] + l22 * z[..., 1]], -1)


def teacher_occupancy(x, m_prev, fld, tau, fwd_axis):
    """x (B, K, T, 2) 질의점(m), m_prev (B, K, T, 2) 경유점 직전 평균점(진행 방위용), tau (T,) 초.
    fld: obj_mean0 (B, O, 2), obj_vel (B, O, 2), obj_cov0 (B, O, 2, 2), obj_grow (B, O), obj_op (B, O), obj_valid (B, O) bool.
    반환 A (B, K, T) 누적 불투명도, w (B, K, T, O) 칸별 불투명도, mu (B, T, O, 2) 시각 τ 의 교사 평균."""
    mu = fld["obj_mean0"][:, None] + fld["obj_vel"][:, None] * tau[None, :, None, None]                 # (B,T,O,2)
    eye = torch.eye(2, device=x.device, dtype=x.dtype)
    cov = fld["obj_cov0"][:, None] + (fld["obj_grow"][:, None] * tau[None, :, None]).pow(2)[..., None, None] * eye  # (B,T,O,2,2)
    hd = x.new_zeros(x.shape)
    d0 = (x - m_prev)
    nr = d0.norm(dim=-1, keepdim=True)
    fb = torch.zeros(2, device=x.device, dtype=x.dtype); fb[fwd_axis] = 1.0
    hd = torch.where(nr > 0.1, d0 / nr.clamp_min(1e-6), fb.expand_as(d0))
    v = torch.stack([-hd[..., 1], hd[..., 0]], -1)
    ce = (EGO_L ** 2 / 12.0) * hd[..., :, None] * hd[..., None, :] + (EGO_W ** 2 / 12.0) * v[..., :, None] * v[..., None, :]  # (B,K,T,2,2)
    C = cov[:, None] + ce[:, :, :, None]                                                                   # (B,K,T,O,2,2)
    d = x[:, :, :, None, :] - mu[:, None]                                                                  # (B,K,T,O,2)
    a, b, dd = C[..., 0, 0], C[..., 0, 1], C[..., 1, 1]
    det = (a * dd - b * b).clamp_min(1e-9)
    q = (dd * d[..., 0] ** 2 - 2 * b * d[..., 0] * d[..., 1] + a * d[..., 1] ** 2) / det
    w = (fld["obj_op"][:, None, None] * torch.exp(-0.5 * q)).clamp(max=ALPHA_MAX) * fld["obj_valid"][:, None, None].to(x.dtype)
    A = 1.0 - torch.prod(1.0 - w, -1)
    return A, w, mu


def teacher_eps(z, mean_m, fld, r, r2, s1m, tau, aniso_cov, splat_sigma, fwd_axis, reflect=True, direction=True):
    """교사 장으로 정한 잡음. z (B,N,T,2) ~ N(0,I) 정규화 공간, mean_m (B,N,T,2) 평균점(m), r·r2 (B,N,T) ~ U[0,1),
    s1m (B,1,1,2) = sqrt(1−ᾱ_t)·norm_scale (정규화 잡음 1 단위의 m 크기), aniso_cov = 부모 _aniso_cov, tau (T,).
    반환 eps (B,N,T,2) 정규화 공간, 진단 dict(aligned, reflected, alpha, occ)."""
    B, N, T, _ = z.shape
    P = mean_m.reshape(B, -1, 2)
    zf = z.reshape(B, -1, 2).to(P.dtype)
    if direction and fld["line_pts"].shape[1] > 0:
        rho, J = polyline_splat(P, fld["line_pts"], fld["line_w"], splat_sigma)                        # (B,K,L), (B,K,2,2)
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
        d = eps * s1m                                                                                     # m 좌표 변위
        x = mean_m + d
        m_prev = torch.cat([torch.zeros_like(mean_m[:, :, :1]), mean_m[:, :, :-1]], 2)
        A, w, mu = teacher_occupancy(x, m_prev, fld, tau, fwd_axis)                                       # (B,N,T), (B,N,T,O)
        g = mu[:, None] - mean_m[:, :, :, None]                                                           # (B,N,T,O,2) 평균점 → 교사 물체
        g = g / g.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        nv = (w[..., None] * g).sum(-2)
        nn_ = nv.norm(dim=-1, keepdim=True)
        nh = nv / nn_.clamp_min(1e-12)
        dn = (d * nh).sum(-1)
        refl = (r2 < A) & (dn > 0) & (nn_[..., 0] > 1e-9)
        d2 = d - 2.0 * dn[..., None] * nh
        d = torch.where(refl[..., None], d2, d)
        eps = d / s1m
        occ = A
    return eps.to(z.dtype), dict(aligned=has.reshape(B, N, T), reflected=refl, alpha=alpha.reshape(B, N, T), occ=occ)


@PLUGIN_LAYERS.register_module()
class TeacherSplattedPlanDiffusion(MapAlignedPlanTruncatedDiffusion):
    """teacher_mode: "off" = 부모와 비트 동일, "teacher" = 교사 장 잡음(set_teacher_field 로 넣은 장; 섞기 군은 하네스가 공여 장을 넣는다)."""

    def __init__(self, *args, teacher_mode="off", wp_dt=0.5, teacher_reflect=True, teacher_direction=True, **kwargs):
        super().__init__(*args, **kwargs)
        self._init_teacher(teacher_mode, wp_dt, teacher_reflect, teacher_direction)

    def _init_teacher(self, teacher_mode, wp_dt, teacher_reflect=True, teacher_direction=True):
        assert teacher_mode in ("off", "teacher"), teacher_mode
        self.teacher_mode = teacher_mode
        self.wp_dt = float(wp_dt)
        self.teacher_reflect = bool(teacher_reflect)
        self.teacher_direction = bool(teacher_direction)
        self.teacher_field = None
        self.teacher_diag = None
        self._r2_cache = {}

    @classmethod
    def convert(cls, mod, teacher_mode="off", wp_dt=0.5, teacher_reflect=True, teacher_direction=True):
        """이미 만든(체크포인트를 읽은) 부모 모듈을 이 클래스로 바꾼다(매개변수·버퍼 그대로, 추론 하네스용)."""
        assert type(mod) is MapAlignedPlanTruncatedDiffusion, type(mod)
        mod.__class__ = cls
        mod._init_teacher(teacher_mode, wp_dt, teacher_reflect, teacher_direction)
        return mod

    def set_teacher_field(self, fld):
        self.teacher_field = fld

    def forward(self, anchor, map_memory=None):
        if self.teacher_mode == "off":
            return super().forward(anchor, map_memory)
        if self.teacher_field is None:
            raise RuntimeError("teacher_mode='teacher' 인데 교사 장이 없다(set_teacher_field 먼저) — 조용히 부모로 바꾸지 않음")
        B, N, D = anchor.shape
        T = self.ego_fut_ts
        a = (anchor.reshape(B, N, T, 2) - self.norm_offset) / self.norm_scale
        if self.training:
            t = self._sample_t(B, anchor.device)
            z = torch.randn_like(a)
            r = torch.rand(a.shape[:-1], device=anchor.device, dtype=a.dtype)
            r2 = torch.rand(a.shape[:-1], device=anchor.device, dtype=a.dtype)
        else:
            t = torch.full((B,), self.infer_t, device=anchor.device, dtype=torch.long)
            shp = (1,) + tuple(a.shape[1:]) if self.infer_noise_broadcast else tuple(a.shape)
            nk = (shp, a.dtype, anchor.device, self.infer_seed)
            if nk not in self._infer_noise_cache:   # 부모와 같은 생성·캐시(같은 z·r 값)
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
        tau = torch.arange(1, T + 1, device=anchor.device, dtype=torch.float32) * self.wp_dt
        fld = {k: (v.float() if v.dtype.is_floating_point else v) for k, v in self.teacher_field.items()}
        with torch.no_grad():
            s1m = (s1.float() * self.norm_scale.float())                                                  # (B,1,1,2)
            eps, diag = teacher_eps(z.float(), mean_m.detach().float(), fld, r.float(), r2.float(), s1m, tau,
                                    self._aniso_cov, self.splat_sigma, self.forward_axis,
                                    reflect=self.teacher_reflect, direction=self.teacher_direction)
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
