# 신규(2026-12-01): GGS(교사 기반 Gaussian 특징 splatting) 디코더 결선 — 설계 docs/ggs_planner_design_20261201.md §3·§6(남은 구현 1).
#   사용자 승인 12-01 19 시 "GGS 관문 진행". 기존 소스는 고치지 않는다: SparseOneDecoderMeanFlow(plan_meanflow.py)를 상속하고,
#   머리는 같은 파일 묶음의 PlanMeanFlowHeadGGS(ggs_teacher.py)를 쓴다. 등록은 tools/ggs_decoder_register.py(GGS config 만 import).
#   기존 config(mf 군 포함)는 이 파일을 import 하지 않으므로 동작이 비트 동일하다.
#
#   [결선 — 디코더 forward 1 회당]
#   (a) 교사 슬롯 토큰: qwen_hidden(LoadTeacherCacheNusc, 폴더 번호 qwen_type) 중 detection(유형 1, 8 칸 × 21 토큰)·map(유형 4, 68 토큰)만 골라
#       디코더의 **동결** 교사 사영 qwen_token_attn.project_kv(1536→512→256 + LN + 유형 임베딩, no_grad)를 지난 뒤 마스크 평균
#       → 물체 슬롯 (B,8,256), 지도 (B,256)(12 지도 Gaussian 이 같은 벡터). project_kv 는 토큰 단위 MLP 라 '사영 뒤 평균'으로 한다
#       (평균 은닉을 MLP 에 넣으면 학습 분포 밖 입력 — 설계 §3.1-4 의 '평균 → 사영'과 순서만 다르고 출처·동결은 같다).
#       teacher_source='donor'(G-shuf)면 qwen_hidden_ggs(LoadTeacherDonorSlotsNavsim: 공여 token 의 detection·map 폴더)를 쓴다.
#       디코더 본체의 교사 교차 어텐션은 세 군 모두 실제 교사(qwen_hidden) 그대로다(GGS 경로만 바뀜, §3.1-5).
#   (b) 영상 특징: FPN stride 16 수준(동결 학생 특징, detach)에서 교사 Gaussian 중심(물체 = 교사 시각 0 위치 + 클래스 z, 지도 = z 0)을
#       projection_mat 로 투영해 쌍선형 표집(grid_sample, align_corners=False), 보이는 카메라 평균(안 보이면 0). no_grad.
#       섞기 군은 공여 위치를 **이 장면 영상**에 투영한다(장면 대응만 깨짐, §3.1-5·§7-4).
#   (c) 교사 Gaussian 문맥: PlanMeanFlowHeadGGS.build_context(teacher_geom_obj/map ← LoadTeacherGeomNavsim). 'off' 는 머리가 전부 무효로 둔다.
#   (d) 학습: 저장분 _ggs_stash 에 (gs, fld, ctx, 투영, 영상 크기, L_rec 표적 = 같은 stride 16 특징 detach). loss 에서 부모(mf)와 **같은 난수 순서**로
#       MeanFlow 손실을 다시 계산하되 행 색인 row2s = arange(B).repeat_interleave(n_draws) 로 렌더 문맥을 넘기고, λ_rec·L_rec(머리의 rec_weight,
#       사전 고정 0.1)를 더한다. 추론: 부모 forward 의 sample 호출에 렌더 문맥(row2s = arange(B).repeat_interleave(48))을 넘긴다(T2 와 같은 방식).
#   (e) 검사(위반 = 즉시 예외, 건너뛰지 않음): 교사 기하·슬롯·투영 입력 존재, 폴더 토큰 수(168·68), 영상 크기와 FPN stride 일치,
#       img_metas 의 teacher_geom_src(실제 = 자기 token, 공여 = 자기 아님)와 공여 슬롯 출처 일치, 공여 슬롯이 실제와 비트 동일하면 예외.
import torch
import torch.nn.functional as F
from mmcv.parallel import DataContainer as DC
from mmdet.datasets.builder import PIPELINES
from mmdet.models import HEADS

from ...encoder.vl_tokens_cache.loading import LoadTeacherCacheNusc, TEACHER_CACHE_FOLDERS
from .ggs_teacher import PlanMeanFlowHeadGGS, teacher_gaussians
from .plan_meanflow import SparseOneDecoderMeanFlow, meanflow_sample_prior

__all__ = ["SparseOneDecoderMeanFlowGGS", "LoadTeacherDonorSlotsNavsim", "pool_teacher_slots", "sample_img_feats",
           "pick_fpn_level", "DET_TYPE", "MAP_TYPE"]

DET_TYPE = TEACHER_CACHE_FOLDERS.index("detection")   # 1
MAP_TYPE = TEACHER_CACHE_FOLDERS.index("map")         # 4
N_SLOT, SLOT_LEN, MAP_LEN, N_MAP_G = 8, 21, 68, 12


def pool_teacher_slots(project, qh, qm, qt):
    """qh (B,L,1536), qm (B,L), qt (B,L) 폴더 번호 → (obj_tok (B,8,D), map_tok (B,12,D)) — 동결 사영 뒤 마스크 평균, 기울기 없음.
    project(h, t) = 디코더 qwen_token_attn.project_kv(h, qwen_type=t, dtype=float32)[0]."""
    qt = qt.long()
    det, mp = qt == DET_TYPE, qt == MAP_TYPE
    B = qh.shape[0]
    nd, nm = det.sum(1), mp.sum(1)
    if not (bool((nd == N_SLOT * SLOT_LEN).all()) and bool((nm == MAP_LEN).all())):
        raise ValueError(f"GGS 슬롯: detection 토큰 {nd.tolist()}(기대 {N_SLOT * SLOT_LEN}), map 토큰 {nm.tolist()}(기대 {MAP_LEN})")
    sel = det | mp
    L2 = N_SLOT * SLOT_LEN + MAP_LEN
    with torch.no_grad():
        h2, t2, m2 = qh[sel].reshape(B, L2, qh.shape[-1]), qt[sel].reshape(B, L2), qm[sel].reshape(B, L2)
        kv = project(h2, t2).float()                                                   # (B,L2,D)
        d2 = t2 == DET_TYPE                                                            # 고른 줄 안에서 다시 나눔(폴더 순서 유지)
        D = kv.shape[-1]
        kd = kv[d2].reshape(B, N_SLOT, SLOT_LEN, D)
        md = m2[d2].reshape(B, N_SLOT, SLOT_LEN).float()
        obj = (kd * md[..., None]).sum(2) / md.sum(2, keepdim=True).clamp_min(1.0)
        km = kv[~d2].reshape(B, MAP_LEN, D)
        mm = m2[~d2].reshape(B, MAP_LEN).float()
        mt = (km * mm[..., None]).sum(1) / mm.sum(1, keepdim=True).clamp_min(1.0)
    return obj.detach(), mt[:, None].expand(B, N_MAP_G, D).detach()


def pick_fpn_level(feature_maps, image_wh, stride):
    """디코더 feature_maps(DFA 형식 [col_feats, spatial_shape, scale_start_index] 또는 수준 목록 (B,N,C,H,W)) → 영상/특징 비가 stride 인
    수준 (B,N,C,h,w). 정확히 하나가 아니면 예외."""
    if isinstance(feature_maps, (list, tuple)) and len(feature_maps) == 3 and torch.is_tensor(feature_maps[0]) \
            and feature_maps[0].dim() == 3 and feature_maps[1].dtype == torch.int64:
        from ....ops import feature_maps_format
        groups = feature_maps_format(list(feature_maps), inverse=True)
        levels = [torch.cat([g[i] for g in groups], 1) for i in range(len(groups[0]))]
    else:
        levels = list(feature_maps)
    W, H = image_wh
    hit = [f for f in levels if f.dim() == 5 and f.shape[-1] * stride == W and f.shape[-2] * stride == H]
    if len(hit) != 1:
        raise ValueError(f"GGS: stride {stride} FPN 수준을 하나로 정할 수 없다(영상 {W}×{H}, 수준 {[tuple(f.shape) for f in levels]})")
    return hit[0]


def sample_img_feats(feat, proj, image_wh, mean3, near=0.5):
    """feat (B,N,C,h,w), proj (B,N,4,4) ego→영상 px, mean3 (B,K,3) → (B,K,C): 보이는 카메라(앞·영상 안)의 쌍선형 표집 평균, 없으면 0. 기울기 없음."""
    W, H = image_wh
    with torch.no_grad():
        B, N, C, h, w = feat.shape
        K = mean3.shape[1]
        Xh = torch.cat([mean3, torch.ones_like(mean3[..., :1])], -1).to(proj.dtype)
        hh = torch.einsum("bnij,bkj->bnki", proj, Xh)                                   # (B,N,K,4)
        z = hh[..., 2]
        front = z > near
        uv = hh[..., :2] / z.clamp_min(near)[..., None]
        inside = front & (uv[..., 0] >= 0) & (uv[..., 0] < W) & (uv[..., 1] >= 0) & (uv[..., 1] < H)
        grid = torch.stack([uv[..., 0] / W * 2 - 1, uv[..., 1] / H * 2 - 1], -1)      # align_corners=False: [0, W] → [−1, 1]
        grid = torch.where(inside[..., None], grid, torch.full_like(grid, -2.0))
        s = F.grid_sample(feat.reshape(B * N, C, h, w).float(), grid.reshape(B * N, K, 1, 2).float(), mode="bilinear",
                          padding_mode="zeros", align_corners=False)                       # (B*N,C,K,1)
        s = s[..., 0].reshape(B, N, C, K).permute(0, 1, 3, 2)                           # (B,N,K,C)
        wv = inside.float()
        out = (s * wv[..., None]).sum(1) / wv.sum(1).clamp_min(1.0)[..., None]
    return out.detach()


@HEADS.register_module()
class SparseOneDecoderMeanFlowGGS(SparseOneDecoderMeanFlow):
    """SparseOneDecoderMeanFlow + 교사 Gaussian 특징 렌더 조건(plan_meanflow = PlanMeanFlowHeadGGS, ggs_enable=True)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        pm = self.plan_meanflow
        if pm is None or not isinstance(pm, PlanMeanFlowHeadGGS):
            raise ValueError("SparseOneDecoderMeanFlowGGS 는 plan_meanflow=PlanMeanFlowHeadGGS 가 필요")
        if not pm.ggs_enable:
            raise ValueError("GGS 디코더인데 ggs_enable=False — 꺼진 기준(mf 군)은 SparseOneDecoderMeanFlow 를 쓴다")
        if self.qwen_token_attn is None:
            raise ValueError("GGS 슬롯 토큰은 디코더의 교사 사영(qwen_token_attn)을 쓴다 — 교사 경로가 없는 모델")
        if pm.prior_mode != "splat":
            raise ValueError("GGS 관문 기준은 splat 사전(mf 군)")
        d = self.plan_diffusion
        ns = torch.as_tensor(d.norm_scale).float().reshape(-1).cpu()
        no = torch.as_tensor(d.norm_offset).float().reshape(-1).cpu()
        if not (torch.equal(pm.ggs_norm_scale.cpu(), ns) and torch.equal(pm.ggs_norm_offset.cpu(), no)):
            raise ValueError(f"GGS 정규화 {pm.ggs_norm_scale.tolist()}/{pm.ggs_norm_offset.tolist()} ≠ plan_diffusion {ns.tolist()}/{no.tolist()}")
        self._ggs_stash = None

    # ---------- 입력 ----------
    def _slot_inputs(self, metas):
        pm = self.plan_meanflow
        if pm.teacher_source == "donor":
            qh, qm, qt = metas.get("qwen_hidden_ggs"), metas.get("qwen_mask_ggs"), metas.get("qwen_type_ggs")
            if qh is None or qm is None or qt is None:
                raise RuntimeError("GGS donor: metas 에 qwen_hidden_ggs/mask/type 이 없다(파이프라인 LoadTeacherDonorSlotsNavsim·Collect keys)")
            qh = qh.reshape(qh.shape[0], -1, qh.shape[-1]).to(torch.bfloat16)
            qm = qm.reshape(qm.shape[0], -1)
            qt = qt.reshape(qt.shape[0], -1).long()
        else:
            qh, qm, qt = metas.get("qwen_hidden"), metas.get("qwen_mask"), metas.get("qwen_type")
            if qh is None or qm is None or qt is None:
                raise RuntimeError("GGS: metas 에 qwen_hidden/mask/type 이 없다")
        return qh, qm, qt

    def _check_sources(self, metas, B):
        """img_metas 의 teacher_geom_src·teacher_slots_src 로 출처 규칙을 표본마다 확인."""
        pm = self.plan_meanflow
        im = metas.get("img_metas")
        if isinstance(im, DC):
            im = im.data[0]
        if not isinstance(im, (list, tuple)) or len(im) != B or not all(isinstance(m, dict) for m in im):
            raise RuntimeError("GGS: img_metas(표본별 dict) 가 없다 — 출처 검사 불가")
        for m in im:
            tok, src = m.get("token"), m.get("teacher_geom_src")
            if src is None:
                raise RuntimeError("GGS: img_metas 에 teacher_geom_src 가 없다(Collect meta_keys 에 추가 필요)")
            if pm.teacher_source == "donor":
                if src == tok:
                    raise RuntimeError(f"GGS donor: 교사 기하 출처가 자기 token {tok}")
                if m.get("teacher_slots_src") != src:
                    raise RuntimeError(f"GGS donor: 슬롯 출처 {m.get('teacher_slots_src')} ≠ 기하 출처 {src}(같은 공여 장면이어야 함)")
            elif src != tok:
                raise RuntimeError(f"GGS {pm.teacher_source}: 교사 기하 출처 {src} ≠ 자기 token {tok}")

    def _ggs_context(self, feature_maps, metas):
        pm = self.plan_meanflow
        obj, mp = metas.get("teacher_geom_obj"), metas.get("teacher_geom_map")
        if obj is None or mp is None:
            raise RuntimeError("GGS: metas 에 teacher_geom_obj/map 이 없다(파이프라인 LoadTeacherGeomNavsim·Collect keys)")
        obj, mp = torch.as_tensor(obj).float(), torch.as_tensor(mp).float()
        B = obj.shape[0]
        self._check_sources(metas, B)
        proj, iwh = metas.get("projection_mat"), metas.get("image_wh")
        if proj is None or iwh is None:
            raise RuntimeError("GGS: metas 에 projection_mat/image_wh 가 없다")
        proj = torch.as_tensor(proj).float()
        iwh = torch.as_tensor(iwh)
        wh = iwh.reshape(-1, 2)
        if not bool((wh == wh[:1]).all()):
            raise ValueError(f"GGS: 카메라·표본마다 영상 크기가 다르다 {wh.tolist()}")
        image_wh = (int(wh[0, 0].item()), int(wh[0, 1].item()))
        feat = pick_fpn_level(feature_maps, image_wh, pm.rec_stride).detach().float()
        if feat.shape[:2] != proj.shape[:2] or feat.shape[0] != B:
            raise ValueError(f"GGS: 특징 {tuple(feat.shape)} · 투영 {tuple(proj.shape)} · 교사 기하 배치 {B} 불일치")
        qh, qm, qt = self._slot_inputs(metas)
        if pm.teacher_source == "donor":
            rh, rt = metas.get("qwen_hidden"), metas.get("qwen_type")
            if rh is not None and rt is not None:
                sel_r = (rt.long() == DET_TYPE) | (rt.long() == MAP_TYPE)
                sel_d = (qt == DET_TYPE) | (qt == MAP_TYPE)
                a = rh[sel_r].reshape(B, -1, rh.shape[-1])
                b = qh[sel_d].reshape(B, -1, qh.shape[-1])
                if a.shape == b.shape and bool((a == b).all(-1).all(-1).any()):
                    raise RuntimeError("GGS donor: 공여 슬롯 토큰이 실제 교사와 비트 동일한 표본 — 공여 표 오류")
        obj_tok, map_tok = pool_teacher_slots(
            lambda h, t: self.qwen_token_attn.project_kv(h, qwen_type=t, dtype=torch.float32)[0], qh, qm, qt)
        g0 = teacher_gaussians(obj, mp, pm.calib)
        m_obj = torch.cat([g0["obj_knots"][:, :, 0], g0["obj_z"][..., None]], -1)       # (B,8,3)
        obj_img = sample_img_feats(feat, proj, image_wh, m_obj)
        map_img = sample_img_feats(feat, proj, image_wh, g0["map_mean3"])
        gs, fld, ctx = pm.build_context(obj, mp, obj_tok, map_tok, obj_img, map_img)
        return dict(gs=gs, fld=fld, ctx=ctx, proj=proj, image_wh=image_wh, target=feat)

    # ---------- forward ----------
    def forward(self, img, feature_maps, metas):
        pm = self.plan_meanflow
        g = self._ggs_context(feature_maps, metas)
        if self.training:
            outs = super().forward(img, feature_maps, metas)
            self._ggs_stash = g
            return outs
        B = g["gs"]["obj_valid"].shape[0]
        orig_sample = pm.sample

        def sample_ggs(e, h, y):
            R = e.shape[0]
            if R % B:
                raise RuntimeError(f"GGS 추론: 행 {R} 이 배치 {B} 로 나눠지지 않는다")
            row2s = torch.arange(B, device=e.device).repeat_interleave(R // B)
            return orig_sample(e, h, y, dict(ctx=g["ctx"], row2s=row2s))
        pm.sample = sample_ggs
        try:
            outs = super().forward(img, feature_maps, metas)
        finally:
            del pm.sample   # 인스턴스 속성 제거 → 클래스 메서드로 복귀
        if self.meanflow_last is None or self.meanflow_last["traj"].shape[0] != B:
            raise RuntimeError("GGS 추론: MeanFlow 출력 배치 불일치")
        return outs

    # ---------- loss ----------
    def loss(self, det_output, map_output, ego_output, plan_output, motion_output, data):
        """부모(SparseOneDecoderMeanFlow.loss)의 MeanFlow 부분을 같은 난수 순서로 다시 계산하며 렌더 문맥을 넘긴다. + λ_rec·L_rec."""
        pm = self.plan_meanflow
        losses = super(SparseOneDecoderMeanFlow, self).loss(det_output, map_output, ego_output, plan_output, motion_output, data)
        st, self._mf_stash = self._mf_stash, None
        g, self._ggs_stash = self._ggs_stash, None
        if st is None or g is None:
            raise RuntimeError("MeanFlow GGS: forward(학습) 저장분 없이 loss 호출")
        gt, gm = self.get_gt_trajs(data, self.plan_anchor_refer)
        tgt, _ = self.get_clean_anchor_plan_target(gt, gm, data)
        B, N, D = st["y"].shape
        if g["gs"]["obj_valid"].shape[0] != B:
            raise RuntimeError("MeanFlow GGS: 렌더 문맥 배치 불일치")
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
        gctx = dict(ctx=g["ctx"], row2s=ar.repeat_interleave(K))                      # 행 순서 (B, K) → 표본 b 의 K 행
        loss, diag = pm.meanflow_loss(self._mf_norm(x_m).reshape(R, D), self._mf_norm(e_m).reshape(R, D),
                                      h.reshape(R, -1), self._mf_norm(y).reshape(R, D), valid.reshape(R, D), gctx=gctx)
        losses["plan_loss_meanflow"] = loss
        losses["plan_meanflow_mse"] = diag["mf_mse"]
        if pm.ggs_rec is not None:
            lr = pm.rec_loss(g["gs"], g["fld"], g["proj"], g["image_wh"], g["target"])
            losses["plan_loss_ggs_rec"] = lr
        with torch.no_grad():
            losses["plan_ggs_gate"] = pm.ggs_cond.gate.detach().abs().mean()
            va = torch.cat([g["gs"]["obj_valid"], g["gs"]["map_valid"]], 1).float()
            losses["plan_ggs_n_valid"] = va.sum(1).mean()
        return losses


@PIPELINES.register_module()
class LoadTeacherDonorSlotsNavsim(LoadTeacherCacheNusc):
    """G-shuf 군(teacher_source='donor')의 교사 슬롯 토큰. 공여 token(표: LoadTeacherGeomNavsim 과 같은 donor_map — 로그 단위 Sattolo,
    고정점 없음, checks.ok 필수)의 교사 캐시 폴더(기본 detection·map)를 qwen_hidden_ggs / qwen_mask_ggs / qwen_type_ggs 로 넣고
    teacher_slots_src(공여 token)를 남긴다. 실제 교사 키(qwen_hidden 등)는 건드리지 않는다. 표에 없는 token·고정점은 예외(건너뛰지 않음).
    T2 의 LoadTeacherDonorNavsim(plan_meanflow_t2.py, 다른 에이전트 파일)과 같은 규칙이나 키 이름·폴더가 달라 따로 둔다."""

    def __init__(self, map_file, folders=("detection", "map"), **kwargs):
        super().__init__(folders=list(folders), **kwargs)
        import json
        with open(map_file) as f:
            m = json.load(f)
        if not m.get("checks", {}).get("ok", False):
            raise ValueError(f"LoadTeacherDonorSlotsNavsim: {map_file} 검사 통과 기록이 없다")
        self.donor = m["donor"]

    def __call__(self, input_dict):
        tok = input_dict.get("token")
        if tok not in self.donor:
            raise KeyError(f"LoadTeacherDonorSlotsNavsim: 공여 표에 {tok} 가 없다")
        d = self.donor[tok]
        if d == tok:
            raise RuntimeError(f"LoadTeacherDonorSlotsNavsim: 고정점 {tok}")
        out = super().__call__(dict(token=d))
        input_dict["qwen_hidden_ggs"] = out["qwen_hidden"]
        input_dict["qwen_mask_ggs"] = out["qwen_mask"]
        input_dict["qwen_type_ggs"] = out["qwen_type"]
        input_dict["teacher_slots_src"] = d
        return input_dict
