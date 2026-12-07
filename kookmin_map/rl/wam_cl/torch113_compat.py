# torch 1.13(hipad venv, CLAUDE.md: 업그레이드 금지) 에서 WAM 학생(FPN bf16, 서버는 torch 2.x)을 돌리기 위한 최소 호환 패치.
#   F.interpolate(mode='nearest') 가 CUDA BFloat16 을 지원하지 않는다 → fp32 로 올려 계산 후 bf16 으로 되돌림.
#   최근접 보간은 값 복사뿐이라 bf16→fp32→bf16 왕복이 무손실 = 결과 비트 동일.
import torch
import torch.nn.functional as F

_orig_interpolate = F.interpolate


def _interpolate(input, size=None, scale_factor=None, mode="nearest", align_corners=None, recompute_scale_factor=None, antialias=False):
    if input.dtype == torch.bfloat16 and mode == "nearest":
        return _orig_interpolate(input.float(), size, scale_factor, mode, align_corners, recompute_scale_factor, antialias).to(torch.bfloat16)
    return _orig_interpolate(input, size, scale_factor, mode, align_corners, recompute_scale_factor, antialias)


if not getattr(F.interpolate, "_wam_patched", False):
    _interpolate._wam_patched = True
    F.interpolate = _interpolate
