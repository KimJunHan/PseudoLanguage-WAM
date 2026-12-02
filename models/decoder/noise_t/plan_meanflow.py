# 신규(2026-11-30): 사용자 요청 "mean flow diffusion 개념을 도입해서 성능 개선을 시도하자" — MeanFlow(Geng et al., 2025,
#   "Mean Flows for One-step Generative Modeling", arXiv 2505.13447) 계획 후보 생성기. 설계 문서 docs/meanflow_planner_20261130.md.
#   기존 소스는 고치지 않는다(새 파일 + 새 등록 모듈 tools/plan_meanflow_register.py + 새 config). 기존 config 는 이 파일을 import 하지
#   않으므로 동작이 비트 동일하다. 새 디코더 클래스도 plan_meanflow=None(또는 enable=False)이면 부모 SparseOneDecoder 와 같은 코드만 탄다.
#
#   [구성]
#   - 디코더(SparseOneDecoder)는 종전 그대로 돈다(지도 정렬 잘린 확산 앵커 입력 → 6 층 계단식 x0 예측, 기존 계획 손실 그대로).
#   - 마지막 계획 refine 층의 질의 h_k = instance_feature + anchor_embed (B, 48, 256)와 그 층의 x0 예측 ŷ_k(detach)를 조건으로,
#     가벼운 u-머리(adaLN-Zero MLP)가 평균 속도 u_θ(z_t, r, t | h_k, ŷ_k) 를 낸다. JVP 는 이 머리만 지난다
#     (디코더 전체를 u 로 쓰면 deformable_aggregation CUDA 확장에 forward-mode AD 가 없고, 시간 뱅크 상태가 한 프레임에 두 번 갱신된다).
#   - 경로(논문 기본): 정규화 공간((x − norm_offset)/norm_scale, 기존 확산과 같은 정규화)에서 z_t = (1 − t)·x + t·e, t = 1 이 사전 분포.
#     x = 계획 정답(누적 궤적, plan_sft_key 가 있으면 SFT 정답 — 기존 계획 손실과 같은 정답), e = 사전 표본.
#   - 사전 분포 = 기존 지도 정렬 선택적 Gaussian splatting 잡음을 깨끗한 k-means 앵커 a_k 에 시점 prior_t(기본 trunc_steps − 1 = 49)로 입힌 것
#     (MapAlignedPlanTruncatedDiffusion.forward 의 잡음 식을 t 고정으로 그대로 따른다: 평균 sqrt(ᾱ)·a, 차선 정렬 타원·경계 감쇠).
#     정답과 사전의 짝(coupling) = 정답 명령 그룹에서 정답에 가장 가까운 깨끗한 앵커 k*(get_clean_anchor_plan_target — DiffusionDrive 규칙).
#     다른 모드는 이 손실을 받지 않는다(종전 계획 회귀와 같은 승자 독식).
#   - 손실(논문 식 9·11, 알고리즘 1): u_tgt = v − (t − r)·(v·∂_z u + ∂_t u), v = e − x, JVP 접선 (v, 0, 1).
#     L = sg(w)·‖u − sg(u_tgt)‖², w = 1/(‖Δ‖² + c)^p (적응 가중, 논문 기본 p = 1, c = 1e-3). (t, r): 로짓 정규(−0.4, 1.0) 두 개를 뽑아
#     큰 값 t·작은 값 r, 그중 (1 − ratio_r_neq_t)(기본 75 %)는 r = t(논문 기본 r ≠ t 비율 25 %). 시점 조건 = (t, t − r) 임베딩(논문 최선).
#     표본당 n_draws 개 (t, r, e) 를 뽑는다(머리가 가벼워 비용 무시 가능).
#     시점 임베딩 입력은 t 그대로(time_scale 1). CPU toy 에서 t×1000(DDPM 관례)은 ∂_t u 가 커져 JVP 표적이 흔들리고 1 스텝 오차가
#     10 배 나빴다(1,500 step: 0.41 대 0.042, tools/verify_meanflow/test_plan_meanflow_cpu.py 3a 와 같은 toy).
#   - 추론: 48 모드마다 고정 시드 사전 표본 e_k(배치 1 모양에서 뽑아 broadcast → 배치 크기와 무관) → 1 스텝 x̂ = e − u(e, 0, 1),
#     또는 2 스텝(t 1 → 0.5 → 0, 논문 식 12 z_r = z_t − (t − r)·u(z_t, r, t) 를 두 구간에). 마지막 층 계획 예측(prediction[-1])을 x̂ 로 바꾼다.
#     분류 점수(classification)·rescore·시간 뱅크 cache 는 디코더 것 그대로(모드 대응은 앵커 k 로 같음).
#   - 꺼짐 스위치: plan_meanflow=None 또는 enable=False → 머리를 만들지 않고 hook 도 달지 않는다(부모와 같은 계산).
#     replace_output=False → 머리를 계산해 self.meanflow_last 에만 두고 출력은 바꾸지 않는다(디코더 출력 비트 동일 검사용).
#   - 정밀도: 디코더 fp32 구간. 머리·사전 계산은 float32 로 한다.
import math

import torch
from torch import nn
from mmcv.cnn.bricks.registry import PLUGIN_LAYERS
from mmdet.models import HEADS

from ..unified_decoder import SparseOneDecoder

__all__ = ["PlanMeanFlowHead", "SparseOneDecoderMeanFlow", "meanflow_sample_prior"]


def _sin_emb(t, dim, max_period=10000.0):
    """사인 시점 임베딩(diffusion.timestep_embedding 과 같은 식이나 입력 dtype 유지 — JVP·유한 차분 시험이 float64 로 정확하도록)."""
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device, dtype=t.dtype) / half)
    args = t[:, None] * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], -1)


def _modulate(x, shift, scale):
    return x * (1.0 + scale) + shift


class _AdaLNBlock(nn.Module):
    """adaLN-Zero 잔차 MLP 블록(DiT, Peebles & Xie 2023). 게이트 0 초기화 → 시작 시 항등."""

    def __init__(self, d, hidden):
        super().__init__()
        self.norm = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.mlp = nn.Sequential(nn.Linear(d, hidden), nn.SiLU(), nn.Linear(hidden, d))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(d, 3 * d))
        nn.init.zeros_(self.ada[-1].weight); nn.init.zeros_(self.ada[-1].bias)

    def forward(self, x, c):
        shift, scale, gate = self.ada(c).chunk(3, dim=-1)
        return x + gate * self.mlp(_modulate(self.norm(x), shift, scale))


@PLUGIN_LAYERS.register_module()
class PlanMeanFlowHead(nn.Module):
    """평균 속도 머리 u_θ(z, r, t | h, y). z, y: (R, T*2) 정규화 궤적, r·t: (R,), h: (R, C) 계획 질의."""

    def __init__(self, embed_dims=256, ego_fut_ts=8, hidden_dims=256, num_blocks=3, time_scale=1.0,
                 prior_t=None, n_draws=4, t_mu=-0.4, t_sigma=1.0, ratio_r_neq_t=0.25, adaptive_p=1.0, adaptive_c=1e-3,
                 loss_weight=1.0, infer_steps=1, prior_seed=1000, replace_output=True, cond_on_pred=True, enable=True,
                 prior_mode="splat", gmn_sigma_path=None):
        # 수정(2026-11-30, 추가 군 mf_gmn — docs/meanflow_planner_20261130.md §8): prior_mode="gmn" 이면 사전을 MeanFuser(arXiv 2602.20060)식
        #   자료 적합 Gaussian 혼합으로 — 성분 평균 = 앵커 a_k, 표준편차 σ_{k,t,축}(tools/navsim/meanflow/fit_gmn_sigma.py 산출, 비저장 버퍼).
        #   e = a_k + σ_k ⊙ z (정규화 공간, 지도 정렬·경계 감쇠 없음). 기본 "splat" 은 종전(위 머리말)과 같은 계산.
        super().__init__()
        assert infer_steps in (1, 2), infer_steps
        assert 0.0 <= ratio_r_neq_t <= 1.0 and n_draws >= 1 and t_sigma > 0
        self.embed_dims, self.ego_fut_ts, self.D = embed_dims, ego_fut_ts, ego_fut_ts * 2
        self.time_scale = float(time_scale)
        self.prior_t = prior_t  # None → 디코더의 plan_diffusion.trunc_steps − 1
        self.n_draws, self.t_mu, self.t_sigma, self.ratio = int(n_draws), float(t_mu), float(t_sigma), float(ratio_r_neq_t)
        self.adaptive_p, self.adaptive_c, self.loss_weight = float(adaptive_p), float(adaptive_c), float(loss_weight)
        self.infer_steps, self.prior_seed = int(infer_steps), int(prior_seed)
        self.replace_output, self.cond_on_pred = bool(replace_output), bool(cond_on_pred)
        d = hidden_dims
        self.in_proj = nn.Linear(self.D, d)
        self.h_norm = nn.LayerNorm(embed_dims)
        self.h_proj = nn.Linear(embed_dims, d)
        self.y_proj = nn.Linear(self.D, d) if self.cond_on_pred else None
        self.t_mlp = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.dt_mlp = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList([_AdaLNBlock(d, 2 * d) for _ in range(num_blocks)])
        self.out_norm = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.out_ada = nn.Sequential(nn.SiLU(), nn.Linear(d, 2 * d))
        self.out = nn.Linear(d, self.D)
        for m in (self.out_ada[-1], self.out):
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        self.hidden_dims = d
        self._infer_noise_cache = {}
        assert prior_mode in ("splat", "gmn"), prior_mode
        self.prior_mode = prior_mode
        if prior_mode == "gmn":
            import numpy as np
            assert gmn_sigma_path, "prior_mode='gmn' 은 gmn_sigma_path 필요"
            sg = torch.as_tensor(np.load(gmn_sigma_path)["sigma"], dtype=torch.float32)
            assert sg.ndim == 3 and sg.shape[1:] == (ego_fut_ts, 2) and torch.isfinite(sg).all() and (sg > 0).all(), sg.shape
            self.register_buffer("gmn_sigma", sg, persistent=False)   # (N_anchor, T, 2) 정규화 단위

    # ---------- u_θ ----------
    def cond(self, h, y, r, t):
        """시점과 무관한 조건(h, y)과 (t, t − r) 임베딩의 합. t·r 은 미분 대상이라 따로 받는다."""
        c = self.h_proj(self.h_norm(h))
        if self.y_proj is not None:
            c = c + self.y_proj(y)
        te = _sin_emb(t.to(c.dtype) * self.time_scale, self.hidden_dims)
        de = _sin_emb((t - r).to(c.dtype) * self.time_scale, self.hidden_dims)
        return c + self.t_mlp(te) + self.dt_mlp(de)

    def forward(self, z, r, t, h, y):
        c = self.cond(h, y, r, t)
        x = self.in_proj(z)
        for b in self.blocks:
            x = b(x, c)
        shift, scale = self.out_ada(c).chunk(2, dim=-1)
        return self.out(_modulate(self.out_norm(x), shift, scale))

    # ---------- (t, r) 추출 ----------
    def sample_t_r(self, R, device, generator=None):
        a = torch.sigmoid(torch.randn(R, device=device, generator=generator) * self.t_sigma + self.t_mu)
        b = torch.sigmoid(torch.randn(R, device=device, generator=generator) * self.t_sigma + self.t_mu)
        t, r = torch.maximum(a, b), torch.minimum(a, b)
        eq = torch.rand(R, device=device, generator=generator) >= self.ratio   # 확률 1 − ratio 로 r = t
        r = torch.where(eq, t, r)
        return t, r

    # ---------- 손실(알고리즘 1) ----------
    def dudt_jvp(self, z, r, t, h, y, v):
        """d/dt u(z_t, r, t) = v·∂_z u + ∂_t u (접선 (v, 0, 1)). 표적 계산용이라 기울기를 남기지 않는다."""
        def fn(z_, r_, t_):
            return self.forward(z_, r_, t_, h, y)
        with torch.no_grad():
            _, dudt = torch.func.jvp(fn, (z, r, t), (v, torch.zeros_like(r), torch.ones_like(t)))
        return dudt

    def meanflow_loss(self, x, e, h, y, valid, t=None, r=None):
        """x, e, y: (R, D) 정규화, h: (R, C), valid: (R, D) 경유점 마스크(0/1). 반환 (가중 손실 스칼라, 진단 dict)."""
        R = x.shape[0]
        if t is None:
            t, r = self.sample_t_r(R, x.device)
        z = (1.0 - t)[:, None] * x + t[:, None] * e
        v = e - x
        dudt = self.dudt_jvp(z, r, t, h, y, v)
        u_tgt = (v - (t - r)[:, None] * dudt).detach()
        u = self.forward(z, r, t, h, y)
        err = (u - u_tgt) * valid
        l2 = err.pow(2).sum(-1)                                                   # (R,)
        w = 1.0 / (l2.detach() + self.adaptive_c).pow(self.adaptive_p)
        row = (valid.sum(-1) > 0).to(l2.dtype)
        loss = (w * l2 * row).sum() / row.sum().clamp_min(1.0)
        return self.loss_weight * loss, dict(mf_mse=(l2 * row).sum().detach() / row.sum().clamp_min(1.0))

    # ---------- 추론(식 12) ----------
    def sample(self, e, h, y):
        R = e.shape[0]
        one = torch.ones(R, device=e.device, dtype=e.dtype)
        if self.infer_steps == 1:
            return e - self.forward(e, 0.0 * one, one, h, y)
        half = 0.5 * one
        zm = e - 0.5 * self.forward(e, half, one, h, y)
        return zm - 0.5 * self.forward(zm, 0.0 * one, half, h, y)


def meanflow_sample_prior(diff, anchor, map_memory, t_idx, z, r=None):
    """사전 표본 e (m 좌표, (B, N, T*2)). MapAlignedPlanTruncatedDiffusion.forward(plan_diffusion_map.py 368–389 행)의 잡음 식을
    시점 t_idx 고정·주어진 z (B,N,T,2)·r (B,N,T) 로 그대로 따른다(지도 정렬 타원 + 경계 감쇠). 지도 기억이 없거나 부모(등방) 모듈이면
    등방 잡음. 전부 기울기 없음(사전 표본은 상수)."""
    with torch.no_grad():
        B, N, D = anchor.shape
        a = (anchor.reshape(B, N, diff.ego_fut_ts, 2).float() - diff.norm_offset) / diff.norm_scale
        sa, s1 = diff.sqrt_ab[t_idx], diff.sqrt_1mab[t_idx]
        uses_map = bool(getattr(diff, "uses_map_memory", False)) and map_memory is not None
        if not uses_map:
            x_t = (sa * a + s1 * z) * diff.norm_scale + diff.norm_offset
        else:
            if not diff.selective:
                r = None
            mean_n = sa * a
            mean_m = mean_n * diff.norm_scale + diff.norm_offset
            eps = diff._aniso_eps(z, mean_m, map_memory, r)
            x_t = (mean_n + s1 * eps) * diff.norm_scale + diff.norm_offset
            if diff.clip_to_boundary:
                if diff.noise_mode == "splat":
                    clip = diff._soft_boundary(mean_m, x_t, map_memory)
                else:
                    clip = diff._clip_boundary(mean_m, x_t, map_memory)
                if clip is not None:
                    f, crossed = clip
                    clipped = mean_m + f[..., None].to(x_t.dtype) * (x_t - mean_m)
                    x_t = torch.where(crossed[..., None], clipped, x_t)
        return x_t.reshape(B, N, D)


def _copy_map_memory(mm):
    if mm is None:
        return None
    if isinstance(mm, dict):
        return {k: (v.detach().clone() if torch.is_tensor(v) else v) for k, v in mm.items()}
    raise TypeError(f"plan_map_memory 형식 {type(mm)}")


@HEADS.register_module()
class SparseOneDecoderMeanFlow(SparseOneDecoder):
    """SparseOneDecoder + MeanFlow 계획 후보 머리. plan_meanflow=None(또는 enable=False)이면 부모와 같은 계산."""

    def __init__(self, *args, plan_meanflow: dict = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.plan_meanflow = None
        if plan_meanflow is not None and plan_meanflow.get("enable", True):
            from mmcv.utils import build_from_cfg
            self.plan_meanflow = build_from_cfg(dict(plan_meanflow), PLUGIN_LAYERS)
            if "plan" not in self.task_select or "plan" not in self.query_select:
                raise ValueError("plan_meanflow 는 계획 과제·질의가 있을 때만")
            if [tuple(t) for t in self.plan_anchor_types] != [("temp", "2hz")] or tuple(self.plan_anchor_refer) != ("temp", "2hz"):
                raise ValueError(f"plan_meanflow 는 plan_anchor_types=[('temp','2hz')] 전용: {self.plan_anchor_types}")
            if self.plan_diffusion is None:
                raise ValueError("plan_meanflow 는 사전 분포에 plan_diffusion(잡음 일정·정규화·지도 정렬 잡음)을 쓴다")
            if self.plan_meanflow.ego_fut_ts != self.ego_fut_ts:
                raise ValueError(f"ego_fut_ts 불일치 {self.plan_meanflow.ego_fut_ts} ≠ {self.ego_fut_ts}")
            pt = self.plan_meanflow.prior_t
            self.mf_prior_t = int(self.plan_diffusion.trunc_steps - 1 if pt is None else pt)
            assert 0 <= self.mf_prior_t < self.plan_diffusion.sqrt_ab.numel()
            if self.plan_meanflow.prior_mode == "gmn":  # 수정(2026-11-30): 추가 군 mf_gmn — σ 표가 앵커 수·순서([명령][모드])와 맞아야 함
                if self.plan_meanflow.gmn_sigma.shape[0] != self.plan_instance_bank.anchor.shape[0]:
                    raise ValueError(f"gmn_sigma {tuple(self.plan_meanflow.gmn_sigma.shape)} ≠ 앵커 {tuple(self.plan_instance_bank.anchor.shape)}")
        self.meanflow_last = None
        self._mf_stash = None

    # ---------- 정규화 ----------
    def _mf_norm(self, traj):  # (..., T*2) m → 정규화
        d = self.plan_diffusion
        s = traj.shape
        return ((traj.reshape(*s[:-1], self.ego_fut_ts, 2).float() - d.norm_offset) / d.norm_scale).reshape(s)

    def _mf_denorm(self, traj):
        d = self.plan_diffusion
        s = traj.shape
        return (traj.reshape(*s[:-1], self.ego_fut_ts, 2) * d.norm_scale + d.norm_offset).reshape(s)

    def _mf_gmn_prior(self, anchor, sigma, z):
        """수정(2026-11-30): 추가 군 mf_gmn. anchor (B,N,D) m, sigma (B,N,T,2) 정규화, z (B,N,T,2) → e (B,N,D) m. 기울기 없음."""
        with torch.no_grad():
            B, N, D = anchor.shape
            a = self._mf_norm(anchor).reshape(B, N, self.ego_fut_ts, 2)
            return self._mf_denorm((a + sigma * z).reshape(B, N, D))

    def _mf_infer_noise(self, N, device):
        key = (N, str(device))
        cache = self.plan_meanflow._infer_noise_cache
        if key not in cache:
            g = torch.Generator(device=device); g.manual_seed(self.plan_meanflow.prior_seed)
            z = torch.randn((1, N, self.ego_fut_ts, 2), generator=g, device=device, dtype=torch.float32)
            gr = torch.Generator(device=device); gr.manual_seed(self.plan_meanflow.prior_seed + 1)
            r = torch.rand((1, N, self.ego_fut_ts), generator=gr, device=device, dtype=torch.float32)
            cache[key] = (z, r)
        return cache[key]

    def forward(self, img, feature_maps, metas):
        if self.plan_meanflow is None:
            return super().forward(img, feature_maps, metas)
        cap = {}

        def pre_diff(mod, args, kwargs):
            cap["anchor"] = args[0] if args else kwargs["anchor"]
            cap["map_memory"] = kwargs.get("map_memory")

        def post_refine(mod, args, out):
            inst, anc_emb = args[0], args[2]
            use = args[3] if len(args) > 3 else True
            cap["h"] = inst + anc_emb if use else inst
            cap["y"] = out[0]
            cap["n_refine_calls"] = cap.get("n_refine_calls", 0) + 1

        hd = self.plan_diffusion.register_forward_pre_hook(pre_diff, with_kwargs=True)
        hr = self.plan_refine[-1].register_forward_hook(post_refine)
        try:
            outs = super().forward(img, feature_maps, metas)
        finally:
            hd.remove(); hr.remove()
        if "h" not in cap or "anchor" not in cap:
            raise RuntimeError("MeanFlow: plan_refine[-1] 또는 plan_diffusion 이 호출되지 않았다")
        if cap["n_refine_calls"] != 1:
            raise RuntimeError(f"MeanFlow: plan_refine[-1] 이 {cap['n_refine_calls']} 번 호출(1 번이어야 함)")
        h, y = cap["h"].float(), cap["y"].detach().float()
        anchor = cap["anchor"].detach().float()
        mm = _copy_map_memory(cap["map_memory"]) if getattr(self.plan_diffusion, "uses_map_memory", False) else None
        if self.training:
            self._mf_stash = dict(h=h, y=y, anchor=anchor, map_memory=mm)
            return outs
        # 추론: 모드마다 고정 시드 사전 표본 → 1(또는 2) 스텝
        B, N, D = y.shape
        z, r = self._mf_infer_noise(N, y.device)
        if self.plan_meanflow.prior_mode == "gmn":  # 수정(2026-11-30): 추가 군 mf_gmn — 앵커별 자료 적합 σ
            e_m = self._mf_gmn_prior(anchor, self.plan_meanflow.gmn_sigma[None].expand(B, -1, -1, -1), z.expand(B, -1, -1, -1))
        else:
            e_m = meanflow_sample_prior(self.plan_diffusion, anchor, mm, self.mf_prior_t,
                                        z.expand(B, -1, -1, -1), r.expand(B, -1, -1))
        with torch.no_grad():
            x_hat = self.plan_meanflow.sample(self._mf_norm(e_m).reshape(B * N, D), h.reshape(B * N, -1),
                                              self._mf_norm(y).reshape(B * N, D))
        traj = self._mf_denorm(x_hat.reshape(B, N, D))
        self.meanflow_last = dict(traj=traj.detach(), prior=e_m.detach(), decoder_pred=y.detach())
        if self.plan_meanflow.replace_output:
            plan_output = outs[3]
            pred = traj.to(plan_output["prediction"][-1].dtype).reshape(B, 1, N, self.ego_fut_ts, 2).clone()
            pred[..., 1:, :] = pred[..., 1:, :] - pred[..., :-1, :].clone()
            plan_output["prediction"][-1] = pred
        return outs

    def loss(self, det_output, map_output, ego_output, plan_output, motion_output, data):
        losses = super().loss(det_output, map_output, ego_output, plan_output, motion_output, data)
        if self.plan_meanflow is None:
            return losses
        st, self._mf_stash = self._mf_stash, None
        if st is None:
            raise RuntimeError("MeanFlow: forward(학습) 저장분 없이 loss 호출")
        gt, gm = self.get_gt_trajs(data, self.plan_anchor_refer)                       # (B,T,2) 변위, (B,T)
        tgt, _ = self.get_clean_anchor_plan_target(gt, gm, data)                       # (B,1) 명령 그룹 안 모드
        B, N, D = st["y"].shape
        n_mode = self.ego_fut_mode
        cmd = data["gt_ego_fut_cmd"].argmax(dim=-1) if self.ego_fut_cmd > 1 else torch.zeros(B, dtype=torch.long, device=gt.device)
        k = (cmd * n_mode + tgt[:, 0]).long()                                          # (B,) 전체 48 중 승자
        K = self.plan_meanflow.n_draws
        ar = torch.arange(B, device=k.device)
        anc = st["anchor"][ar, k][:, None].expand(B, K, D).contiguous()                # (B,K,D)
        mm = st["map_memory"]
        z = torch.randn((B, K, self.ego_fut_ts, 2), device=anc.device, dtype=torch.float32)
        r = torch.rand((B, K, self.ego_fut_ts), device=anc.device, dtype=torch.float32)
        if self.plan_meanflow.prior_mode == "gmn":  # 수정(2026-11-30): 추가 군 mf_gmn — 승자 앵커의 σ
            e_m = self._mf_gmn_prior(anc, self.plan_meanflow.gmn_sigma[k][:, None].expand(B, K, -1, -1), z)
        else:
            e_m = meanflow_sample_prior(self.plan_diffusion, anc, mm, self.mf_prior_t, z, r)  # (B,K,D) m
        x_m = gt.float().cumsum(dim=-2).reshape(B, 1, D).expand(B, K, D)
        valid = gm.float()[:, :, None].expand(B, self.ego_fut_ts, 2).reshape(B, 1, D).expand(B, K, D)
        h = st["h"][ar, k][:, None].expand(B, K, -1)
        y = st["y"][ar, k][:, None].expand(B, K, D)
        R = B * K
        loss, diag = self.plan_meanflow.meanflow_loss(self._mf_norm(x_m).reshape(R, D), self._mf_norm(e_m).reshape(R, D),
                                                      h.reshape(R, -1), self._mf_norm(y).reshape(R, D), valid.reshape(R, D))
        losses["plan_loss_meanflow"] = loss
        losses["plan_meanflow_mse"] = diag["mf_mse"]   # 'loss' 가 이름에 없으면 mmdet 은 기록만 하고 합에 넣지 않는다
        return losses
