# 수정(2026-12-01): 사용자 결정 "지도 개선 후보 C1 진행" — 새 파일(기존 QwenTokenAttn 무수정, 상속).
#   C1 = 교사 연결 기여 후보: 지도 질의 행의 교사 토큰 교차 어텐션 로짓에 기하 편향 −τ_h(q)·D_rel 을 더한다.
#   교사 경로: laq_cache/context 의 첫 1,080 토큰 = 6 캠(TEACHER_CAMS 순서) × 10 × 18 칸 영상 토큰(원본 1600×900 균등 격자,
#   tools/vla_teacher/laq_cache_layout.py · tools/teacher2b_geom/residual_probe.py 와 같은 배치). 나머지 토큰(context 텍스트·답 6 폴더)은 편향 0.
#   D_rel = (칸 거리 − 그 질의의 최소 칸 거리): 가장 가까운 칸이 0 이라 텍스트·답 토큰(0)과 기준이 같다.
#   τ = Linear(256, 8)(헤드별), 초기화는 R1(상류 distance_tau)과 같게 weight 0·bias U(0, 2).
#   검출·계획·자차 행과 DN 패스(검출 행만)는 부모 계산 그대로. 게이트 F + g⊙A 그대로(지도 구간 게이트).
#   교사 섞기·가림 대조는 파이프라인(teacher_ctrl.py)에서 하므로 이 모듈은 갈래마다 같다(같은 매개변수).
import torch
import torch.nn as nn
from mmcv.cnn.bricks.registry import ATTENTION

from ..language_fusion.qwen_token_attn import QwenTokenAttn
from .geo_attn import biased_flash_mha, teacher_cell_distance, TEACHER_GRID

__all__ = ["GeoQwenTokenAttn"]

N_IMG_TOKENS = 6 * TEACHER_GRID[0] * TEACHER_GRID[1]   # 1,080


@ATTENTION.register_module()
class GeoQwenTokenAttn(QwenTokenAttn):
    def __init__(self, geo_tau_bias_init=(0.0, 2.0), num_heads=8, **kwargs):
        super().__init__(num_heads=num_heads, **kwargs)
        if self.route_type_ids is not None:
            raise ValueError("GeoQwenTokenAttn: route_segs 와 함께 쓰지 않는다(지도 행 K/V = 전체 토큰 가정)")
        if len(self.seg_bounds) < 2:
            raise ValueError("GeoQwenTokenAttn: seg_bounds = [det_end, map_end] 가 필요하다")
        self.geo_tau = nn.Linear(self.embed_dims, num_heads)
        self.geo_tau_bias_init = tuple(geo_tau_bias_init)
        self._geo_state = None          # 디코더(SparseOneDecoderDNGeo)가 공유 dict 를 넣는다
        self.init_weight()

    def init_weight(self):
        nn.init.zeros_(self.geo_tau.weight)
        nn.init.uniform_(self.geo_tau.bias, *self.geo_tau_bias_init)

    def forward(self, query, qwen_hidden, qwen_mask=None, layer_idx=0, qwen_type=None, kv=None, mask_all_valid=None,
                row_offset=0):
        out = super().forward(query, qwen_hidden, qwen_mask=qwen_mask, layer_idx=layer_idx, qwen_type=qwen_type, kv=kv,
                              mask_all_valid=mask_all_valid, row_offset=row_offset)
        s0, s1 = int(self.seg_bounds[0]) - int(row_offset), int(self.seg_bounds[1]) - int(row_offset)
        N = query.shape[1]
        if s1 <= 0 or s0 >= N:
            return out                  # 이 호출에 지도 행이 없다(DN 패스 = 검출 행만)
        if s0 < 0 or s1 > N:
            raise RuntimeError(f"GeoQwenTokenAttn: 지도 구간 [{s0},{s1}) 이 쿼리 {N} 행에 일부만 있다")
        st = self._geo_state
        if st is None or st.get("map_anchor") is None or st.get("l2i") is None:
            raise RuntimeError("GeoQwenTokenAttn: 기하 상태(map_anchor·teacher_l2i)가 없다 — SparseOneDecoderDNGeo·TeacherCamMatNusc 확인")
        if kv is None:
            kv, qwen_type = self.project_kv(qwen_hidden, qwen_type, query.dtype)
        if mask_all_valid is None:
            mask_all_valid = qwen_mask is None or bool(qwen_mask.bool().all())
        if not mask_all_valid:
            raise NotImplementedError("GeoQwenTokenAttn: 교사 토큰 패딩이 있는 입력은 지원하지 않는다(고정 길이 캐시)")
        if qwen_type is not None and not bool((qwen_type[:, :N_IMG_TOKENS] == 0).all()):
            raise RuntimeError("GeoQwenTokenAttn: 앞 1,080 토큰이 context(유형 0)가 아니다 — 교사 폴더 순서 확인")
        map_anchor = st["map_anchor"]
        if map_anchor.shape[1] != s1 - s0:
            raise RuntimeError(f"GeoQwenTokenAttn: 지도 앵커 {map_anchor.shape[1]} != 지도 행 {s1 - s0}")
        B, Nm = map_anchor.shape[:2]
        L = kv.shape[1]
        with torch.no_grad():
            d = teacher_cell_distance(map_anchor.float().reshape(B, Nm, -1, 2), st["l2i"].float())   # (B, Nm, 1080)
            d = d - d.amin(dim=-1, keepdim=True)
            D = d.new_zeros(B, Nm, L)
            D[..., :N_IMG_TOKENS] = d
        qm = query[:, s0:s1]
        tau = self.geo_tau(qm).permute(0, 2, 1)                     # (B, H, Nm)
        bias = -D[:, None].to(tau.dtype) * tau[..., None]           # (B, H, Nm, L)
        a = biased_flash_mha(self.attn, qm, kv, bias)
        li = min(int(layer_idx), self.gate.shape[0] - 1)
        g = (self.gate_sep[li][self.sep_gate_segs.index(1)] if 1 in self.sep_gate_segs else self.gate[li][1])
        if not self.training and self.eval_gate_scale != 1.0:
            g = g * self.eval_gate_scale
        out = out.clone()
        out[:, s0:s1] = qm + g.to(a.dtype) * a
        return out
