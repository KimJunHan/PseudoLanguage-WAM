# 수정(2026-11-26): 사용자 지시 "지도 쪽 — 언어 기반 확산 방법으로 성능 개선" — 새 파일.
#   SparseOneDecoderMapDiff = 부모 통합 디코더(한 줄도 바꾸지 않음) + 지도 폴리라인 언어 조건 절단 확산 정제기(refiner.py).
#   설계·판정 규칙 docs/nusc_map_lang_diffusion_20261126.md.
#
# [정보 흐름 — 누설 없음]
#   - 부모 forward 가 정합 쿼리(검출·지도·계획·자차) 전부를 먼저 끝까지 계산한다. 정제기는 그 뒤에, 그 출력(detach)과 GT(학습)만 읽는다.
#     → 정합 쿼리 순전파 값은 정제기 유무와 무관하다(시험 T1: 켬/끔 디코더 출력 비트 동일).
#   - 잡음 GT 그룹과 실제 예측 그룹은 잡음 제거기를 따로 부른다(텐서가 섞이지 않음) → 잡음 GT 가 실제 예측 출력에 영향을 줄 길이 없다(시험 T2).
#   - 시간 은행(map_instance_bank.cache)은 부모 forward 안에서 정제 전 값으로 이미 저장된다 → 정제 결과가 다음 프레임 디코더로 들어가지 않는다.
# [평가] eval 모드에서 마지막 층 지도 예측을 정제한 값으로 바꾼다(post_process 는 output_idx=-1). 점수·클래스·품질은 그대로.
#   정제 전 값은 map_output["prediction_unrefined"] 로 남긴다(진단용).
import torch
import torch.nn.functional as F

from mmcv.cnn.bricks.registry import PLUGIN_LAYERS
from mmcv.utils import build_from_cfg
from mmdet.core import reduce_mean
from mmdet.models import HEADS

from ..unified_decoder import SparseOneDecoder
from .refiner import MapLangDiffusionRefiner

__all__ = ["SparseOneDecoderMapDiff"]


@HEADS.register_module()
class SparseOneDecoderMapDiff(SparseOneDecoder):
    def __init__(self, map_refiner=None, map_refiner_loss=None, **kwargs):
        super().__init__(**kwargs)
        if map_refiner is None:
            raise ValueError("SparseOneDecoderMapDiff: map_refiner 설정이 필요하다(끄려면 부모 디코더를 쓴다)")
        if not ("map" in self.query_select and "map" in self.task_select):
            raise ValueError("지도 정제기는 map 쿼리·과제가 있어야 한다")
        if self.with_close_loop or self.plan_grad_isolation:
            raise ValueError("지도 정제기: 폐루프 은행·계획 기울기 격리와 함께 쓰는 규칙은 정하지 않았다(1단계 전용)")
        self.map_refiner = build_from_cfg(map_refiner, PLUGIN_LAYERS)
        if not isinstance(self.map_refiner, MapLangDiffusionRefiner):
            raise ValueError(type(self.map_refiner).__name__)
        lc = dict(map_refiner_loss or {})
        unknown = set(lc) - {"weight_real", "weight_noise", "beta"}
        if unknown:
            raise ValueError(f"map_refiner_loss 알 수 없는 키 {sorted(unknown)}")
        self.md_w_real = float(lc.get("weight_real", 5.0))
        self.md_w_noise = float(lc.get("weight_noise", 5.0))
        self.md_beta = float(lc.get("beta", 0.01))
        self._md_ctx = None
        self._md_assign = None

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        # 수정(검토 SHOULD-4): 평가 load_checkpoint 는 strict=False 라 정제기 키가 빠져도 경고만 낸다 → 그러면 정제기가 무작위 초기값으로
        #   조용히 결과를 망친다. 체크포인트에 정제기 키가 하나라도 빠지면 즉시 멈춘다(정제기 없는 체크포인트는 부모 디코더 config 로 평가).
        want = [prefix + "map_refiner." + k for k in self.map_refiner.state_dict().keys()]
        lost = [k for k in want if k not in state_dict]
        if lost:
            raise RuntimeError(f"지도 정제기 가중치가 체크포인트에 없다({len(lost)}/{len(want)} 키, 예 {lost[0]}). "
                               "정제기 없는 체크포인트는 부모 디코더 평가 config(test_e0_ddp4.py)로 평가할 것")
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)

    def init_weights(self):
        super().init_weights()          # 정제기 변형 집계의 init_weight 도 여기서(modules() 순회)
        self.map_refiner.init_weights()  # 정제량 머리 0 초기화

    # ------------------------------------------------------------------ 순전파
    def forward(self, img, feature_maps, metas):
        out = super().forward(img, feature_maps, metas)
        det_output, map_output, ego_output, plan_output, motion_output = out
        if self.training:
            self._md_ctx = dict(feature_maps=feature_maps, metas=metas)
            return out
        self._md_ctx = None
        pred = map_output["prediction"][-1]
        cls = map_output["classification"][-1].argmax(-1)
        refined = self.map_refiner.sample(pred.detach(), cls, feature_maps, metas)
        map_output["prediction_unrefined"] = pred
        map_output["prediction"] = list(map_output["prediction"][:-1]) + [refined]
        return det_output, map_output, ego_output, plan_output, motion_output

    # ------------------------------------------------------------------ 손실
    def _batched_assign(self, det_outs, map_outs, data):
        out = super()._batched_assign(det_outs, map_outs, data)
        self._md_assign = out["map"][-1] if out.get("map") else None   # 마지막 층 정합 = 주 손실과 같은 값
        return out

    def loss(self, det_output, map_output, ego_output, plan_output, motion_output, data):
        self._md_assign = None
        losses = super().loss(det_output, map_output, ego_output, plan_output, motion_output, data)
        if self.training:
            if self._md_ctx is None or self._md_assign is None:
                raise RuntimeError("지도 정제기: 학습 손실인데 forward 문맥 또는 마지막 층 정합이 없다")
            losses.update(self.loss_map_refiner(map_output, data))
        self._md_ctx = None
        self._md_assign = None
        return losses

    def _line_loss(self, preds, target, valid, num, weight, prefix):
        out = {}
        if weight == 0:
            return out
        L = len(preds)
        tn = self.map_sampler.normalize_line(target.float())
        for k, p in enumerate(preds):
            pn = self.map_sampler.normalize_line(p.float())
            l = F.smooth_l1_loss(pn, tn, beta=self.md_beta, reduction="none").sum(-1)
            out[f"{prefix}_{k}"] = (weight / L) * (l * valid.float()).sum() / num
        return out

    def loss_map_refiner(self, map_output, data):
        ctx = self._md_ctx
        fm, metas = ctx["feature_maps"], ctx["metas"]
        R = self.map_refiner
        kv, kpm = R.teacher_kv(metas.get("qwen_hidden"), metas.get("qwen_mask"))
        out = {}
        # (1) 실제 예측 그룹
        pred = map_output["prediction"][-1].detach().float()
        cls = map_output["classification"][-1].detach().argmax(-1)
        B, Q = pred.shape[:2]
        t = torch.full((B, Q), R.t_star, dtype=torch.long, device=pred.device)
        outs = R.denoise(pred, t, cls, fm, metas, kv, kpm)
        _, reg_target, _ = self._md_assign
        reg_target = reg_target[..., : pred.shape[-1]].float()
        valid = torch.logical_not(torch.all(reg_target == 0, dim=-1))
        if not torch.isfinite(reg_target[valid]).all():
            raise RuntimeError("지도 정제기: 정합 목표에 비유한 값")
        num = reduce_mean(valid.sum().float()).clamp(min=1.0)
        out.update(self._line_loss(outs, torch.where(valid[..., None], reg_target, torch.zeros_like(reg_target)),
                                   valid, num, self.md_w_real, "map_refine_loss_real"))
        # (2) 잡음 GT 그룹(그룹마다 따로 호출)
        for g in range(R.num_noise_groups):
            d = R.noised_gt(data["gt_map_pts"], data["gt_map_labels"], pred.device)
            if d is None:   # 배치 전체에 지도 GT 없음: 같은 키를 0 으로(기울기 없음)
                for k in range(len(R.layers)):
                    out[f"map_refine_loss_noise{g}_{k}"] = pred.sum() * 0.0
                continue
            outs = R.denoise(d["x_t"], d["t"], d["cls"], fm, metas, kv, kpm, key_padding=d["attn_pad"])
            v = ~d["pad"]
            num = reduce_mean(v.sum().float()).clamp(min=1.0)
            out.update(self._line_loss(outs, d["x0"], v, num, self.md_w_noise, f"map_refine_loss_noise{g}"))
        return out
