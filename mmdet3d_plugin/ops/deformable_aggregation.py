import os  # 수정(2026-11-11): 평가 전용 결정적 순전파 스위치(HIPAD_DAF_DETERMINISTIC) 읽기

import torch
from torch.autograd.function import Function, once_differentiable

from . import deformable_aggregation_ext

# 수정(2026-11-11): 평가 재현성 — 원본 순전파 커널은 atomicAdd 로 pts×cams×scales 항을 더해 합산 순서가 실행마다 달라진다.
#   환경변수 HIPAD_DAF_DETERMINISTIC=1 일 때만(호출 시점에 읽음) 별도 확장 daf_det/deformable_aggregation_det_ext 의
#   고정 순서·원자 연산 없는 순전파를 쓴다. 기본(미설정·그 밖의 값)은 종전과 완전히 같은 경로이며, 새 확장은 스위치가 켜진
#   첫 호출에서만 지연 import 하므로 기본 프로세스는 새 .so 를 읽지도 않는다.
#   역전파는 바꾸지 않는다: backward 는 저장된 입력(순전파 커널과 무관하게 같은 텐서)만으로 원본 확장의 grad 커널을 부른다.
_DAF_DET_ENV = "HIPAD_DAF_DETERMINISTIC"
_daf_det_ext = None


def _daf_det_forward():
    global _daf_det_ext
    if _daf_det_ext is None:
        from .daf_det import deformable_aggregation_det_ext as _m
        _daf_det_ext = _m
    return _daf_det_ext.deformable_aggregation_det_forward


class DeformableAggregationFunction(Function):
    @staticmethod
    def forward(
        ctx,
        mc_ms_feat,
        spatial_shape,
        scale_start_index,
        sampling_location,
        weights,
    ):
        # output: [bs, num_pts, num_embeds]
        mc_ms_feat = mc_ms_feat.contiguous().float()
        spatial_shape = spatial_shape.contiguous().int()
        scale_start_index = scale_start_index.contiguous().int()
        sampling_location = sampling_location.contiguous().float()
        weights = weights.contiguous().float()
        if os.environ.get(_DAF_DET_ENV) == "1":  # 수정(2026-11-11): 명시적 스위치일 때만 결정적 순전파
            fwd = _daf_det_forward()
        else:
            fwd = deformable_aggregation_ext.deformable_aggregation_forward
        output = fwd(
            mc_ms_feat,
            spatial_shape,
            scale_start_index,
            sampling_location,
            weights,
        )
        ctx.save_for_backward(
            mc_ms_feat,
            spatial_shape,
            scale_start_index,
            sampling_location,
            weights,
        )
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        (
            mc_ms_feat,
            spatial_shape,
            scale_start_index,
            sampling_location,
            weights,
        ) = ctx.saved_tensors
        mc_ms_feat = mc_ms_feat.contiguous().float()
        spatial_shape = spatial_shape.contiguous().int()
        scale_start_index = scale_start_index.contiguous().int()
        sampling_location = sampling_location.contiguous().float()
        weights = weights.contiguous().float()

        grad_mc_ms_feat = torch.zeros_like(mc_ms_feat)
        grad_sampling_location = torch.zeros_like(sampling_location)
        grad_weights = torch.zeros_like(weights)
        deformable_aggregation_ext.deformable_aggregation_backward(
            mc_ms_feat,
            spatial_shape,
            scale_start_index,
            sampling_location,
            weights,
            grad_output.contiguous(),
            grad_mc_ms_feat,
            grad_sampling_location,
            grad_weights,
        )
        return (
            grad_mc_ms_feat,
            None,
            None,
            grad_sampling_location,
            grad_weights,
        )
