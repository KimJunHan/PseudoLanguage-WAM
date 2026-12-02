# 신규(2026-12-01): 사용자 승인 "MeanFlow 개선 3번 경로(학습안) 바로 진행" — 설계 docs/teacher_linked_splat_meanflow_20261201.md §10.
#   기존 plan_meanflow.py·디코더·config 는 고치지 않는다(상속 + 새 등록 모듈 tools/plan_meanflow_t2_register.py + 새 config).
#
#   원인 진단(§9.1): G1 의 MeanFlow 후보는 점수 보정 문제가 아니라 (b) 후보 질(평균 EPDMS −18)과 (c) 자차 현재 상태와의 불연속
#   (첫 0.5 s 속도 오차 0.26 → 0.82 m/s, HC 실패 1.4 → 20 %)이 원인이다. 이 파일은 두 가지를 더한다.
#   (a) T2 — 교사 은닉 토큰 gated cross-attn. u_θ 머리의 첫 블록 뒤 잔차에 g ⊙ Attn(LN(x), K_T, V_T) 를 더한다.
#       g 는 채널별, 0 초기화라 시작할 때 머리는 기존 PlanMeanFlowHead 와 같은 계산이다.
#       K_T·V_T 는 디코더가 이미 쓰는 교사 사영(qwen_token_attn.project_kv, 동결)의 256 차원 출력에 새 선형 k·v 를 씌운 것이고, 마스크(qwen_mask)를 쓴다.
#       교사 출처 teacher_source:
#         'real'  : 이 표본의 교사(metas['qwen_hidden'])
#         'donor' : 섞기 대조. 다른 로그의 교사(metas['qwen_hidden_mf'])를 쓴다. 파이프라인 LoadTeacherDonorNavsim 이 고정점 없는 로그 단위 순열 표로 읽는다.
#                   디코더 본체의 교사 경로는 그대로 실제 교사를 쓴다. T2 경로만 어긋난다.
#       끔 대조는 teacher_attn=False 로 한다(머리에 T2 모듈이 없음, 운동학 손실만).
#   (b) 운동학(승차감·시간 일관성) 손실. 학습 중 1 스텝 표본 x̂ = e − u(e, 0, 1) 을 m 단위로 되돌리고, 자차 현재 상태(ego_status 의 vx, vy, ax, ay)에서
#       시작하는 2 Hz 차분 신호를 문턱 초과분의 pseudo-Huber 로 벌한다. 신호는 다음과 같다.
#         - 첫 구간 속도 불연속
#         - 종가속(상·하한)
#         - 횡가속
#         - 저크 크기
#         - 요 각속도
#       문턱은 navtrain 정답에서 미리 고정했다(tools/navsim/meanflow_t2/calib_kin.py → results/teacher_splat_mf_20261201/kin_calib.json).
#       값은 공식 승차감 한계와 정답 99 백분위 중 큰 쪽이다. numpy 식(calib_kin.kin_np)과 같은 식이며 CPU 시험이 단언한다.
#       기울기는 머리(와 h 를 낸 계획 질의)로만 흐른다. 디코더 x0 경로는 바뀌지 않는다.
#   추론·출력 형식·사전 분포·꺼짐 스위치는 부모와 같다.
import torch
import torch.nn.functional as F
from mmcv.cnn.bricks.registry import PLUGIN_LAYERS
from mmdet.datasets.builder import PIPELINES
from mmdet.models import HEADS
from torch import nn

from ...encoder.vl_tokens_cache.loading import LoadTeacherCacheNusc
from .plan_meanflow import PlanMeanFlowHead, SparseOneDecoderMeanFlow, meanflow_sample_prior

__all__ = ["PlanMeanFlowHeadT2", "SparseOneDecoderMeanFlowT2", "LoadTeacherDonorNavsim", "kin_terms"]

KIN_KEYS = ("dv_start", "lon_max", "lon_min", "lat", "jerk", "yaw")


def kin_terms(cum, v0, a0, dt=0.5):
    """cum (R,T,2) m 누적 위치(원점 = 현재 rear-axle), v0·a0 (R,2) → 신호 dict. tools/navsim/meanflow_t2/calib_kin.kin_np 와 같은 식."""
    p = torch.cat([torch.zeros_like(cum[:, :1]), cum], 1)
    v = (p[:, 1:] - p[:, :-1]) / dt                                             # (R,T,2) 시각 (i+½)dt
    v_start = v0 + 0.5 * dt * a0
    vv = torch.cat([v0[:, None], v], 1)
    T = cum.shape[1]
    tt = torch.cat([cum.new_zeros(1), (torch.arange(T, device=cum.device, dtype=cum.dtype) + 0.5) * dt])
    a = (vv[:, 1:] - vv[:, :-1]) / (tt[1:] - tt[:-1])[None, :, None]
    aa = torch.cat([a0[:, None], a], 1)
    ta = torch.cat([cum.new_zeros(1), 0.5 * (tt[1:] + tt[:-1])])
    j = (aa[:, 1:] - aa[:, :-1]) / (ta[1:] - ta[:-1])[None, :, None]
    sp = v.norm(dim=-1)
    hd = v / sp.clamp_min(0.5)[..., None]
    lon = (a * hd).sum(-1)
    lat = -a[..., 0] * hd[..., 1] + a[..., 1] * hd[..., 0]
    ang = torch.atan2(v[..., 1], v[..., 0]) * (sp > 1.0).to(v.dtype)
    yaw = (ang - torch.cat([torch.zeros_like(ang[:, :1]), ang[:, :-1]], 1)) / dt
    return dict(dv_start=(v[:, 0] - v_start).norm(dim=-1), lon=lon, lat=lat.abs(), jerk=j.norm(dim=-1), yaw=yaw.abs())


def kin_penalty(sig, thr):
    """u = (|s|/문턱 − 1)₊ 의 pseudo-Huber √(1 + u²) − 1(작을 때 ≈ u²/2, 클 때 ≈ u — 초기 큰 위반에서 기울기 유계),
    신호마다 시간 평균 후 합 → (R,)."""
    h = lambda s, t: torch.sqrt(1.0 + F.relu(s / t - 1.0).pow(2)) - 1.0
    out = h(sig["dv_start"], thr["dv_start"])
    out = out + h(sig["lon"], thr["lon_max"]).mean(-1) + h(-sig["lon"], -thr["lon_min"]).mean(-1)
    out = out + h(sig["lat"], thr["lat"]).mean(-1) + h(sig["jerk"], thr["jerk"]).mean(-1) + h(sig["yaw"], thr["yaw"]).mean(-1)
    return out


@PLUGIN_LAYERS.register_module()
class PlanMeanFlowHeadT2(PlanMeanFlowHead):
    def __init__(self, *args, teacher_attn=True, teacher_source="real", teacher_dims=256, n_heads=8,
                 kin_weight=1.0, kin_thr=None, kin_dt=0.5, **kwargs):
        super().__init__(*args, **kwargs)
        assert teacher_source in ("real", "donor"), teacher_source
        self.teacher_attn, self.teacher_source = bool(teacher_attn), teacher_source
        self.kin_weight, self.kin_dt = float(kin_weight), float(kin_dt)
        if self.kin_weight > 0:
            if kin_thr is None or sorted(kin_thr) != sorted(KIN_KEYS):
                raise ValueError(f"kin_thr 는 {KIN_KEYS} 를 모두 가져야 한다: {kin_thr}")
            if not (kin_thr["lon_min"] < 0 and all(kin_thr[k] > 0 for k in KIN_KEYS if k != "lon_min")):
                raise ValueError(f"kin_thr 부호 오류 {kin_thr}")
        self.kin_thr = dict(kin_thr or {})
        d = self.hidden_dims
        if self.teacher_attn:
            assert d % n_heads == 0
            self.n_heads = n_heads
            self.t_norm = nn.LayerNorm(d)
            self.t_q = nn.Linear(d, d)
            self.t_kv_norm = nn.LayerNorm(teacher_dims)
            self.t_k = nn.Linear(teacher_dims, d)
            self.t_v = nn.Linear(teacher_dims, d)
            self.t_o = nn.Linear(d, d)
            self.t_gate = nn.Parameter(torch.zeros(d))   # 0 초기화 → 시작 시 부모와 같은 계산

    # ---------- 교사 K/V ----------
    def teacher_kv(self, kv, mask):
        """kv (G,L,teacher_dims) 동결 사영(기울기 없음), mask (G,L) bool(True = 유효) → dict(k, v, mask). k·v 는 학습 대상."""
        if not self.teacher_attn:
            return None
        if not bool(mask.any(-1).all()):
            raise ValueError("T2: 유효 교사 토큰이 0 개인 표본")
        x = self.t_kv_norm(kv.to(self.t_k.weight.dtype))
        return dict(k=self.t_k(x), v=self.t_v(x), mask=mask)

    def _t_attn(self, x, tkv):
        G, L, d = tkv["k"].shape
        R = x.shape[0]
        if R % G:
            raise ValueError(f"T2: 행 {R} 이 표본 {G} 로 나눠지지 않는다")
        M, nh = R // G, self.n_heads
        dh = d // nh
        q = self.t_q(self.t_norm(x)).reshape(G, M, nh, dh).transpose(1, 2)                 # (G,nh,M,dh)
        k = tkv["k"].reshape(G, L, nh, dh).transpose(1, 2)
        v = tkv["v"].reshape(G, L, nh, dh).transpose(1, 2)
        s = q @ k.transpose(-1, -2) / dh ** 0.5                                              # (G,nh,M,L)
        s = s.masked_fill(~tkv["mask"][:, None, None, :], torch.finfo(s.dtype).min)
        o = (s.softmax(-1) @ v).transpose(1, 2).reshape(R, d)
        return self.t_o(o)

    # ---------- u_θ ----------
    def forward(self, z, r, t, h, y, tkv=None):
        if self.teacher_attn and tkv is None:
            raise RuntimeError("T2: teacher_attn 인데 교사 K/V 가 없다")
        c = self.cond(h, y, r, t)
        x = self.in_proj(z)
        for i, b in enumerate(self.blocks):
            x = b(x, c)
            if i == 0 and self.teacher_attn:
                x = x + self.t_gate * self._t_attn(x, tkv)
        shift, scale = self.out_ada(c).chunk(2, dim=-1)
        from .plan_meanflow import _modulate
        return self.out(_modulate(self.out_norm(x), shift, scale))

    def dudt_jvp(self, z, r, t, h, y, v, tkv=None):
        def fn(z_, r_, t_):
            return self.forward(z_, r_, t_, h, y, tkv)
        with torch.no_grad():
            _, dudt = torch.func.jvp(fn, (z, r, t), (v, torch.zeros_like(r), torch.ones_like(t)))
        return dudt

    def meanflow_loss(self, x, e, h, y, valid, t=None, r=None, tkv=None):
        R = x.shape[0]
        if t is None:
            t, r = self.sample_t_r(R, x.device)
        z = (1.0 - t)[:, None] * x + t[:, None] * e
        v = e - x
        tkv_ng = None if tkv is None else {k: (w.detach() if torch.is_tensor(w) else w) for k, w in tkv.items()}
        dudt = self.dudt_jvp(z, r, t, h, y, v, tkv_ng)
        u_tgt = (v - (t - r)[:, None] * dudt).detach()
        u = self.forward(z, r, t, h, y, tkv)
        err = (u - u_tgt) * valid
        l2 = err.pow(2).sum(-1)
        w = 1.0 / (l2.detach() + self.adaptive_c).pow(self.adaptive_p)
        row = (valid.sum(-1) > 0).to(l2.dtype)
        loss = (w * l2 * row).sum() / row.sum().clamp_min(1.0)
        return self.loss_weight * loss, dict(mf_mse=(l2 * row).sum().detach() / row.sum().clamp_min(1.0))

    def sample(self, e, h, y, tkv=None):
        R = e.shape[0]
        one = torch.ones(R, device=e.device, dtype=e.dtype)
        if self.infer_steps == 1:
            return e - self.forward(e, 0.0 * one, one, h, y, tkv)
        half = 0.5 * one
        zm = e - 0.5 * self.forward(e, half, one, h, y, tkv)
        return zm - 0.5 * self.forward(zm, 0.0 * one, half, h, y, tkv)


@HEADS.register_module()
class SparseOneDecoderMeanFlowT2(SparseOneDecoderMeanFlow):
    """SparseOneDecoderMeanFlow + T2 교사 cross-attn + 운동학 손실. plan_meanflow.type 은 PlanMeanFlowHeadT2 여야 한다."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        pm = self.plan_meanflow
        if pm is None or not isinstance(pm, PlanMeanFlowHeadT2):
            raise ValueError("SparseOneDecoderMeanFlowT2 는 plan_meanflow=PlanMeanFlowHeadT2 가 필요")
        if pm.teacher_attn and self.qwen_token_attn is None:
            raise ValueError("T2 는 디코더의 교사 사영(qwen_token_attn)을 쓴다 — 교사 경로가 없는 모델")
        if pm.prior_mode != "splat":
            raise ValueError("T2 설계는 splat 사전만(§10)")

    def _teacher_kv_raw(self, metas):
        """교사 은닉 → 동결 사영(B,L,256) fp32, 유효 마스크(B,L) bool. 기울기 없음."""
        pm = self.plan_meanflow
        if pm.teacher_source == "real":
            qh, qm, qt = metas.get("qwen_hidden"), metas.get("qwen_mask"), metas.get("qwen_type")
        else:
            qh, qm, qt = metas.get("qwen_hidden_mf"), metas.get("qwen_mask_mf"), metas.get("qwen_type_mf")
            if qh is None:
                raise RuntimeError("T2 donor: metas 에 qwen_hidden_mf 가 없다(파이프라인 LoadTeacherDonorNavsim·Collect keys 확인)")
            qh = qh.reshape(qh.shape[0], -1, qh.shape[-1]).to(torch.bfloat16)
            qm = qm.reshape(qm.shape[0], -1)
            qt = qt.reshape(qt.shape[0], -1).long()
        if qh is None or qm is None:
            raise RuntimeError("T2: 교사 은닉/마스크 없음")
        if pm.teacher_source == "donor":
            rh = metas.get("qwen_hidden")
            if rh is not None and tuple(rh.shape[-2:]) == tuple(qh.shape[-2:]) and bool((rh.reshape(qh.shape) == qh).all()):
                raise RuntimeError("T2 donor: 공여 교사가 실제 교사와 비트 동일 — 순열 표 오류")
        with torch.no_grad():
            kv, _ = self.qwen_token_attn.project_kv(qh, qwen_type=qt, dtype=torch.float32)
        return kv.detach().float(), qm.bool()

    def forward(self, img, feature_maps, metas):
        pm = self.plan_meanflow
        if not pm.teacher_attn:
            self._t2_raw = None
            outs = super().forward(img, feature_maps, metas)
            return outs
        raw = self._teacher_kv_raw(metas)
        self._t2_raw = raw
        if self.training:
            return super().forward(img, feature_maps, metas)   # 저장분(_mf_stash)에 raw 를 loss 에서 쓴다
        return self._forward_infer_t2(img, feature_maps, metas, raw)

    def _forward_infer_t2(self, img, feature_maps, metas, raw):
        """부모 추론 경로와 같되 sample 에 교사 K/V 를 넘긴다(부모 코드의 추론 부분을 그대로 따른다)."""
        pm = self.plan_meanflow
        orig_sample = pm.sample
        tkv = pm.teacher_kv(*raw)
        B = raw[0].shape[0]

        def sample_t2(e, h, y):
            return orig_sample(e, h, y, tkv)
        pm.sample = sample_t2
        try:
            outs = super().forward(img, feature_maps, metas)
        finally:
            del pm.sample   # 인스턴스 속성 제거 → 클래스 메서드로 복귀
        if self.meanflow_last is None or self.meanflow_last["traj"].shape[0] != B:
            raise RuntimeError("T2 추론: MeanFlow 출력 배치 불일치")
        return outs

    def loss(self, det_output, map_output, ego_output, plan_output, motion_output, data):
        pm = self.plan_meanflow
        # 부모 loss 의 MeanFlow 부분을 T2·운동학과 함께 다시 계산하려고 부모의 부모(SparseOneDecoder.loss)를 부른다.
        losses = super(SparseOneDecoderMeanFlow, self).loss(det_output, map_output, ego_output, plan_output, motion_output, data)
        st, self._mf_stash = self._mf_stash, None
        if st is None:
            raise RuntimeError("MeanFlow T2: forward(학습) 저장분 없이 loss 호출")
        raw, self._t2_raw = self._t2_raw, None
        gt, gm = self.get_gt_trajs(data, self.plan_anchor_refer)
        tgt, _ = self.get_clean_anchor_plan_target(gt, gm, data)
        B, N, D = st["y"].shape
        n_mode = self.ego_fut_mode
        cmd = data["gt_ego_fut_cmd"].argmax(dim=-1) if self.ego_fut_cmd > 1 else torch.zeros(B, dtype=torch.long, device=gt.device)
        k = (cmd * n_mode + tgt[:, 0]).long()
        K = pm.n_draws
        ar = torch.arange(B, device=k.device)
        anc = st["anchor"][ar, k][:, None].expand(B, K, D).contiguous()
        z = torch.randn((B, K, self.ego_fut_ts, 2), device=anc.device, dtype=torch.float32)
        r = torch.rand((B, K, self.ego_fut_ts), device=anc.device, dtype=torch.float32)
        e_m = meanflow_sample_prior(self.plan_diffusion, anc, st["map_memory"], self.mf_prior_t, z, r)
        x_m = gt.float().cumsum(dim=-2).reshape(B, 1, D).expand(B, K, D)
        valid = gm.float()[:, :, None].expand(B, self.ego_fut_ts, 2).reshape(B, 1, D).expand(B, K, D)
        h = st["h"][ar, k][:, None].expand(B, K, -1)
        y = st["y"][ar, k][:, None].expand(B, K, D)
        R = B * K
        tkv = None
        if pm.teacher_attn:
            if raw is None or raw[0].shape[0] != B:
                raise RuntimeError("MeanFlow T2: 교사 K/V 저장분 없음/배치 불일치")
            tkv = pm.teacher_kv(*raw)                       # 행 순서 (B, K) → 표본 B 묶음 K 행
        hN, yN, eN = h.reshape(R, -1), self._mf_norm(y).reshape(R, D), self._mf_norm(e_m).reshape(R, D)
        loss, diag = pm.meanflow_loss(self._mf_norm(x_m).reshape(R, D), eN, hN, yN, valid.reshape(R, D), tkv=tkv)
        losses["plan_loss_meanflow"] = loss
        losses["plan_meanflow_mse"] = diag["mf_mse"]
        if pm.kin_weight > 0:
            one = torch.ones(R, device=eN.device)
            x1 = eN - pm.forward(eN, 0.0 * one, one, hN, yN, tkv)               # 1 스텝 표본(기울기 있음)
            cum = self._mf_denorm(x1).reshape(R, self.ego_fut_ts, 2)
            es = data["ego_status"].reshape(B, -1).float()
            if es.shape[1] < 4:
                raise ValueError(f"ego_status 차원 {tuple(es.shape)} — (vx, vy, ax, ay) 필요")
            esm = data.get("ego_status_mask")
            ok = torch.ones(B, device=es.device, dtype=torch.bool) if esm is None else esm.reshape(B, -1)[:, :4].bool().all(-1)
            v0 = es[:, None, 0:2].expand(B, K, 2).reshape(R, 2)
            a0 = es[:, None, 2:4].expand(B, K, 2).reshape(R, 2)
            sig = kin_terms(cum, v0, a0, pm.kin_dt)
            pen = kin_penalty(sig, pm.kin_thr)                                     # (R,)
            rw = ok[:, None].expand(B, K).reshape(R).float()
            losses["plan_loss_mf_kin"] = pm.kin_weight * (pen * rw).sum() / rw.sum().clamp_min(1.0)
            with torch.no_grad():
                losses["plan_mf_dv_start"] = (sig["dv_start"] * rw).sum() / rw.sum().clamp_min(1.0)
        if pm.teacher_attn:
            losses["plan_mf_t2_gate"] = pm.t_gate.detach().abs().mean()
        return losses


@PIPELINES.register_module()
class LoadTeacherDonorNavsim(LoadTeacherCacheNusc):
    """T2 섞기 대조(teacher_source='donor')용. 표본 token 의 공여 token(다른 로그, 고정점 없음)의 교사 캐시를
    qwen_hidden_mf / qwen_mask_mf / qwen_type_mf 로 넣는다. 실제 교사 키(qwen_hidden 등)는 건드리지 않는다.
    표는 tools/navsim/meanflow_t2/make_donor_map.py 산출(checks.ok 기록 필수). 표에 없는 token 은 예외(건너뛰지 않음)."""

    def __init__(self, map_file, **kwargs):
        super().__init__(**kwargs)
        import json
        with open(map_file) as f:
            m = json.load(f)
        if not m.get("checks", {}).get("ok", False):
            raise ValueError(f"LoadTeacherDonorNavsim: {map_file} 검사 통과 기록이 없다")
        self.donor = m["donor"]

    def __call__(self, input_dict):
        tok = input_dict.get("token")
        if tok not in self.donor:
            raise KeyError(f"LoadTeacherDonorNavsim: 공여 표에 {tok} 가 없다")
        d = self.donor[tok]
        if d == tok:
            raise RuntimeError(f"LoadTeacherDonorNavsim: 고정점 {tok}")
        out = super().__call__(dict(token=d))
        input_dict["qwen_hidden_mf"] = out["qwen_hidden"]
        input_dict["qwen_mask_mf"] = out["qwen_mask"]
        input_dict["qwen_type_mf"] = out["qwen_type"]
        return input_dict
