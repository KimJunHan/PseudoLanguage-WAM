# 수정(2026-11-25): 사용자 지시 "교사 기하 개선 사전 시험" — 새 파일. 시각 인코더 영상 단위 순전파(근본 원인 수정).
"""원인(실측 2026-11-25, 7B 생성 스모크 OOM): transformers 4.46.3 Qwen2-VL 시각 인코더는 배치의 모든 영상 패치를 한 줄로 이어
cu_seqlens 로 블록 대각 마스크를 만들고, SDPA(fp32 math 커널)는 이 마스크를 (전체 패치)² 밀집 행렬로 계산한다
(배치 24 × 1,792 패치 → 110 GiB 할당 시도). 어텐션은 영상마다 독립이므로 영상 하나씩 돌려 이어 붙이면 수학적으로 같다
(sft_common.visual_per_image 와 같은 방식). 메모리·연산이 배치 크기에 대해 제곱이 아니라 선형이 된다."""
import types

import torch


def patch_per_image_visual(model):
    vis = model.visual
    if getattr(vis, "_pcg_per_image", False):
        return model
    orig = vis.forward

    def fwd(self, hidden_states, grid_thw):
        sizes = [int(t * h * w) for t, h, w in grid_thw.tolist()]
        if sum(sizes) != hidden_states.shape[0]:
            raise ValueError(f"패치 수 {sum(sizes)} != pixel_values {hidden_states.shape[0]}")
        return torch.cat([orig(p, grid_thw=g[None]) for p, g in zip(hidden_states.split(sizes), grid_thw)], 0)

    vis.forward = types.MethodType(fwd, vis)
    vis._pcg_per_image = True
    return model
