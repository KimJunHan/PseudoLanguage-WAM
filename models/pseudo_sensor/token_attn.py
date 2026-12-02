# 수정(2026-11-17): 사용자 지시 "언어 토큰이 LiDAR와 Radar 3D 정보를 생성하게 해야 한다" — 디코더 교차 어텐션 자리 공유.
#   QwenTokenAttn(수정 없음)을 상속. 달라지는 점은 하나: 디코더가 부르는 project_kv 가 **이미 사영된 K/V 를 그대로** 돌려준다.
#   사영(qwen_token_proj: 1536→512→256→LayerNorm)과 언어 유형 임베딩은 같은 모듈의 같은 파라미터를 검출기가
#   project_language(= QwenTokenAttn.project_kv) 로 먼저 불러 계산하고, 그 결과(언어 토큰)를 가상 센서 생성기가 읽은 뒤
#   [언어 ; 가상 센서] 를 data['qwen_hidden'] 자리에 넣는다(models/pseudo_sensor/detector.py).
#   그래서 디코더(unified_decoder.py, 수정 없음)·게이트(계층·과제·채널별 0 초기화)·flash 교차 어텐션·평가 배율(eval_gate_scale)은
#   LaQ-AD 와 같은 코드를 그대로 지난다. state_dict 키도 LaQ-AD 와 같다(qwen_token_proj·token_type_embed·attn·gate).
#   안전장치: 입력 마지막 차원이 embed_dims(256) 가 아니면(= 1536 원본 언어 토큰이 사영 없이 들어오면) 즉시 실패.
#   route_segs(구간별 폴더 경로)는 가상 센서 유형이 없는 경로 표라 함께 쓸 수 없다 — 켜면 즉시 실패.
from mmcv.cnn.bricks.registry import ATTENTION

from ..decoder.language_fusion.qwen_token_attn import QwenTokenAttn

__all__ = ["PseudoSensorTokenAttn"]


@ATTENTION.register_module()
class PseudoSensorTokenAttn(QwenTokenAttn):
    def __init__(self, **kwargs):
        if kwargs.get("route_segs") is not None:
            raise ValueError("PseudoSensorTokenAttn: route_segs 는 지원하지 않는다(None 으로 둘 것)")
        super().__init__(**kwargs)
        if int(kwargs.get("qwen_hidden_dim", 1536)) == self.embed_dims:
            raise ValueError("PseudoSensorTokenAttn: qwen_hidden_dim == embed_dims 이면 사영 전/후 입력을 구분할 수 없다")

    def project_language(self, qwen_hidden, qwen_type=None, dtype=None):
        """원본 언어 토큰 (B, L, 1536) → 사영 + 유형 임베딩 (B, L, 256). LaQ-AD 의 project_kv 와 같은 계산."""
        return QwenTokenAttn.project_kv(self, qwen_hidden, qwen_type, dtype)

    def project_kv(self, qwen_hidden, qwen_type=None, dtype=None):
        """디코더용: 검출기가 이미 만든 K/V (B, L', 256) 를 dtype 만 맞춰 그대로 돌려준다."""
        if qwen_hidden.shape[-1] != self.embed_dims:
            raise RuntimeError(f"PseudoSensorTokenAttn: K/V 마지막 차원 {qwen_hidden.shape[-1]} != {self.embed_dims} — "
                               f"PseudoSensorSparseDetector 가 언어 사영·가상 센서 합성을 하지 않았다")
        kv = qwen_hidden if dtype is None else qwen_hidden.to(dtype)
        if qwen_type is not None:
            if qwen_type.shape != kv.shape[:2]:
                raise ValueError(f"PseudoSensorTokenAttn: qwen_type {tuple(qwen_type.shape)} != {tuple(kv.shape[:2])}")
            qwen_type = qwen_type.long()
        return kv, qwen_type
