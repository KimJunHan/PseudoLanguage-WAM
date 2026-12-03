# 수정(2026-12-03): reghead 은닉 C1 입력 — 새 파일(원본 qwen_token_attn.py 무수정). 사용자 결정 "권장 1 을 지금 추가하자".
#   C1(교사 gated cross-attn, 출력 F + g ⊙ A)의 K/V 에 v4H 3D 회귀 머리(reghead) 마지막 층 쿼리 특징 300 × 256 을 추가 토큰으로 넣는다.
#   입력 규약(로더 LoadTeacherCacheNuscLightARH): qwen_hidden (B, L_ctx + 300, 1536) 의 마지막 300 행 = reghead 특징([:256], 나머지 0),
#     qwen_type 마지막 300 = RH_TYPE(7, 기존 7 유형 다음 번호), qwen_mask 마지막 300 = reghead attn_mask.
#   사영: context 행 = 기존 사영(1536→512→256→LayerNorm) + 기존 유형 임베딩(context = 0) 그대로.
#         reghead 행 = 새 Linear(256→256) → LayerNorm(256) → + 새 유형 임베딩 rh_type(256, 0 초기화). Linear 은 기본 초기화(학습 가능).
#   초기 안전성: C1 게이트 g 는 기존 그대로 0 초기화(1 단계 처음부터 학습) → step 0 출력 = 기반 경로. 디코더 코드 무수정(같은 project_kv/forward 호출).
#   reghead 점수(decoded score)는 쓰지 않는다(문턱 선택이 새 선택 단계가 되므로) — 300 토큰 모두 같은 자격.
import torch
import torch.nn as nn
from mmcv.cnn.bricks.registry import ATTENTION

from .qwen_token_attn import QwenTokenAttn

RH_TYPE = 7


@ATTENTION.register_module()
class QwenTokenAttnRH(QwenTokenAttn):
    def __init__(self, *args, rh_dim=256, rh_len=300, **kwargs):
        super().__init__(*args, **kwargs)
        if self.num_token_types != RH_TYPE:
            raise ValueError(f"QwenTokenAttnRH: num_token_types {self.num_token_types} != {RH_TYPE}(기존 7 유형 + reghead 별도)")
        self.rh_dim, self.rh_len = int(rh_dim), int(rh_len)
        self.rh_proj = nn.Linear(self.rh_dim, self.embed_dims)
        self.rh_norm = nn.LayerNorm(self.embed_dims)
        self.rh_type = nn.Parameter(torch.zeros(self.embed_dims))

    def project_kv(self, qwen_hidden, qwen_type=None, dtype=None):
        if qwen_type is None:
            raise RuntimeError("QwenTokenAttnRH: qwen_type 이 필요하다(reghead 행 구분)")
        n = self.rh_len
        if qwen_hidden.shape[1] <= n:
            raise ValueError(f"QwenTokenAttnRH: 토큰 {qwen_hidden.shape[1]} ≤ reghead {n}")
        t_ctx, t_rh = qwen_type[:, :-n].long(), qwen_type[:, -n:].long()
        if bool((t_rh != RH_TYPE).any()) or bool((t_ctx >= RH_TYPE).any()):   # 배치 배열 규약 검사(호스트 동기화 1 회)
            raise ValueError("QwenTokenAttnRH: 마지막 300 행이 reghead 유형이 아니거나 context 쪽에 reghead 유형이 있다")
        kv_c, _ = super().project_kv(qwen_hidden[:, :-n], t_ctx, dtype)
        x = qwen_hidden[:, -n:, :self.rh_dim].to(self.rh_proj.weight.dtype)
        kv_r = self.rh_norm(self.rh_proj(x)).to(kv_c.dtype) + self.rh_type.to(kv_c.dtype)
        return torch.cat([kv_c, kv_r], 1), qwen_type.long()
