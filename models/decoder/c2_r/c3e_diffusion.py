# 수정(2026-12-03 19시대): 사용자 지시 "EntON 을 Diffusion 까지 확장 … C3(선택적 Gaussian 잡음 확산 계획) 재설계" — C3-E. 새 파일(부모 무수정, 상속).
#   MapAlignedPlanTruncatedDiffusion(C3)의 선택적 잡음을 장면 Gaussian 의 Eigenentropy 구조로 정한다:
#   계획 잡음 평균점 위치에서 C2-RE 의 E 지도(E/ln3, 유효, cos2θ, sin2θ; θ = 이웃 주고유벡터 ε1 방위)를 표본해
#     유효 칸: ε_m = s_y·z0·û + s(E)·s_x·z1·n̂   (û = ε1 수평 방향, n̂ = 수직, s = norm_scale, s(E) = clamp(√(E/ln3), 0.3, 1))
#              → 정규화 공간 ε_n = ε_m / s. 질서 있는 구조(낮은 E, 차선·경계·차량 옆면)에서는 ε1 에 수직인 횡 잡음이 작다.
#     무효 칸(Gaussian 없음): 부모 C3 규칙(지도 차선 방향 회전 타원 또는 등방) 그대로.
#   E 지도는 디코더(SparseOneDecoderDNC2RE.forward)가 매 forward 앞에 _ectx 로 넣고 끝나면 지운다. _ectx 가 없으면 부모와 비트 동일.
import math

import torch
import torch.nn.functional as Fn
from mmcv.cnn.bricks.registry import PLUGIN_LAYERS

from ..noise_t.plan_diffusion_map import MapAlignedPlanTruncatedDiffusion
from .c2r_decoder import NB, RES, X0

__all__ = ["MapAlignedPlanTruncatedDiffusionE"]


@PLUGIN_LAYERS.register_module()
class MapAlignedPlanTruncatedDiffusionE(MapAlignedPlanTruncatedDiffusion):
    def __init__(self, e_floor=0.3, **kwargs):
        super().__init__(**kwargs)
        self.e_floor = float(e_floor)
        self._ectx = None

    def _aniso_eps(self, z, mean_m, map_memory, r=None):
        base = super()._aniso_eps(z, mean_m, map_memory, r) if map_memory is not None else z
        if self._ectx is None:
            return base
        Em = self._ectx.float()
        B = z.shape[0]
        if Em.shape[0] != B:
            raise RuntimeError(f"C3-E: E 지도 배치 {Em.shape[0]} != {B}")
        P = mean_m.reshape(B, -1, 2).float()
        g = (P - X0) / (NB * RES) * 2 - 1
        v = Fn.grid_sample(Em, g[:, :, None, :], mode="bilinear", padding_mode="zeros", align_corners=False)[..., 0].permute(0, 2, 1)
        e, val, c2, s2 = v.unbind(-1)
        ok = val > 0.5
        th = 0.5 * torch.atan2(s2, c2)
        u = torch.stack([th.cos(), th.sin()], -1); n = torch.stack([-th.sin(), th.cos()], -1)
        se = (e / val.clamp_min(1e-6)).clamp_min(0).sqrt().clamp(self.e_floor, 1.0)
        sc = self.norm_scale.to(P.dtype)
        zf = z.reshape(B, -1, 2).float()
        eps_m = sc[1] * zf[..., :1] * u + (se * sc[0])[..., None] * zf[..., 1:] * n
        eps_n = eps_m / sc
        out = torch.where(ok[..., None], eps_n, base.reshape(B, -1, 2).float())
        return out.reshape(z.shape).to(z.dtype)
