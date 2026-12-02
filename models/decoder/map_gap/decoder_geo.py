# 수정(2026-12-01): 사용자 결정 "지도 개선 후보 R1 + C1 진행" — 새 파일(SparseOneDecoderDN 상속, 부모 코드 무수정).
#   R1(geo_detmap): 각 'gnn' 연산(검출·지도 따로 self-attention, SeparateAttention) 바로 뒤에 det+map 통합 self-attention(GeoDetMapAttention,
#       편향 −τ·D, 상류 get_distance_attn_mask 정의)을 한 번 더 건다. 'gnn' 의 SeparateAttention 은 그대로라 DN 의 "det 단독 그룹" 전제가 유지된다.
#       새 연산 이름을 operation_order 에 넣지 않는다 — 부모 forward 는 모르는 연산을 layers[i] None 으로 조용히 건너뛰기 때문이다.
#       대신 graph_model(index) 를 덮어써 operation_order[index] == 'gnn' 일 때 뒤에 붙인다.
#   C1(geo_teacher): qwen_token_attn 이 GeoQwenTokenAttn 이어야 하고, 지도 앵커·교사 투영 행렬(metas['teacher_l2i'])을 공유 상태로 넘긴다.
#   앵커 얻는 법: det/map 앵커 인코더의 forward_pre_hook 이 정합 쿼리 수(은행 num_anchor: 900 / 100)와 같은 입력만 받아 둔다
#       (시간 앵커 600 개·자차 1 개(검출 인코더 공유)·DN 앵커는 수가 달라 걸리지 않는다). 부모 forward 는 refine 뒤마다 인코더를 다시 부르므로
#       받아 둔 값이 늘 그 계층의 현재 앵커다. 상태는 forward 동안만 있고 끝나면 지운다.
#   DN 패스(학습 전용): DN 쿼리는 graph_model 을 거치지 않고(decoder_dn._dn_self_attn) qwen 은 검출 행만 넣으므로 R1·C1 둘 다 DN 쿼리에는
#       작용하지 않는다 — "DN 쿼리는 지도 쿼리를 보지 않는다" 는 규칙으로 정한다(Sparse4D 의 그룹 마스크 규칙 범위 안).
#   D(거리)는 기울기를 막은 상수 편향이다(상류는 앵커 그래프를 그대로 둠 — 거리 0 대각에서 노름 역전파가 불안정해 막음, 문서 §7 에 표시).
import torch.nn as nn
from mmcv.utils import build_from_cfg
from mmcv.cnn.bricks.registry import ATTENTION
from mmdet.models import HEADS

from ..denoising.decoder_dn import SparseOneDecoderDN
from .geo_attn import GeoDetMapAttention
from .qwen_geo import GeoQwenTokenAttn

__all__ = ["SparseOneDecoderDNGeo"]


@HEADS.register_module()
class SparseOneDecoderDNGeo(SparseOneDecoderDN):
    def __init__(self, geo_detmap=None, geo_teacher=False, **kwargs):
        super().__init__(**kwargs)
        self.geo_teacher = bool(geo_teacher)
        if geo_detmap is None and not self.geo_teacher:
            raise ValueError("SparseOneDecoderDNGeo: geo_detmap·geo_teacher 둘 다 꺼져 있다(이 클래스를 쓸 이유 없음)")
        if not ("det" in self.query_select and "map" in self.query_select):
            raise ValueError("SparseOneDecoderDNGeo: det·map 쿼리가 모두 있어야 한다")
        self._geo_state = None
        self._geo_gnn_slot = {}
        self.geo_detmap_layers = None
        if geo_detmap is not None:
            gnn_idx = [i for i, op in enumerate(self.operation_order) if op == "gnn" and self.layers[i] is not None]
            if not gnn_idx:
                raise ValueError("SparseOneDecoderDNGeo: operation_order 에 gnn 이 없다")
            cfg = dict(geo_detmap)
            cfg.setdefault("type", "GeoDetMapAttention")
            cfg.setdefault("query_select", list(self.query_select))
            self.geo_detmap_layers = nn.ModuleList([build_from_cfg(cfg, ATTENTION) for _ in gnn_idx])
            if not all(isinstance(m, GeoDetMapAttention) for m in self.geo_detmap_layers):
                raise TypeError("SparseOneDecoderDNGeo: geo_detmap 은 GeoDetMapAttention 이어야 한다")
            self._geo_gnn_slot = {i: k for k, i in enumerate(gnn_idx)}
        if self.geo_teacher:
            if not isinstance(self.qwen_token_attn, GeoQwenTokenAttn) or "qwen_attn" not in self.operation_order:
                raise ValueError("SparseOneDecoderDNGeo: geo_teacher 는 qwen_attn 연산 + GeoQwenTokenAttn 이 필요하다")
        elif isinstance(self.qwen_token_attn, GeoQwenTokenAttn):
            raise ValueError("SparseOneDecoderDNGeo: GeoQwenTokenAttn 인데 geo_teacher=False")
        self._n_det = int(self.det_instance_bank.num_anchor)
        self._n_map = int(self.map_instance_bank.num_anchor)
        self.det_anchor_encoder.register_forward_pre_hook(self._make_hook("det_anchor", self._n_det))
        self.map_anchor_encoder.register_forward_pre_hook(self._make_hook("map_anchor", self._n_map))

    def _make_hook(self, key, n):
        def hook(module, inputs):
            st = self._geo_state
            if st is not None and st.get("open", False) and inputs[0].dim() == 3 and inputs[0].shape[1] == n:
                st[key] = inputs[0]
        return hook

    def forward(self, img, feature_maps, metas):
        st = dict(open=True, det_anchor=None, map_anchor=None, l2i=None)
        if self.geo_teacher:
            l2i = metas.get("teacher_l2i") if isinstance(metas, dict) else None
            if l2i is None:
                raise RuntimeError("SparseOneDecoderDNGeo: metas['teacher_l2i'] 가 없다 — 파이프라인 TeacherCamMatNusc·Collect keys 확인")
            if l2i.dim() != 4 or l2i.shape[1:] != (6, 4, 4):
                raise ValueError(f"teacher_l2i 모양 {tuple(l2i.shape)} != (B, 6, 4, 4)")
            st["l2i"] = l2i
        self._geo_state = st
        if self.geo_teacher:
            self.qwen_token_attn._geo_state = st
        try:
            return super().forward(img, feature_maps, metas)
        finally:
            st["open"] = False
            self._geo_state = None
            if self.geo_teacher:
                self.qwen_token_attn._geo_state = None

    def _stream_group_exit(self, k, bank_idx):
        # DN 패스가 여기서 돈다 — 그 동안은 앵커를 받지 않는다(DN 앵커가 정합 앵커 자리를 덮지 않게).
        if self._geo_state is not None:
            self._geo_state["open"] = False
        return super()._stream_group_exit(k, bank_idx)

    def graph_model(self, index, query, key=None, value=None, query_pos=None, key_pos=None, **kwargs):
        out = super().graph_model(index, query, key, value, query_pos=query_pos, key_pos=key_pos, **kwargs)
        slot = self._geo_gnn_slot.get(index)
        if slot is None:
            return out
        st = self._geo_state
        if st is None or st["det_anchor"] is None or st["map_anchor"] is None:
            raise RuntimeError("SparseOneDecoderDNGeo: gnn 시점에 det/map 앵커가 없다")
        return self.geo_detmap_layers[slot](out, query_pos=query_pos, num_anchor_cumsum=kwargs["num_anchor_cumsum"],
                                            geo_anchors=(st["det_anchor"], st["map_anchor"]))
