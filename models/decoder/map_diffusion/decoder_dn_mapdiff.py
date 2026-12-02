# 수정(2026-11-30): 사용자 승인 "설계+학습 기동 승인"(11-30) — 새 파일. 언어 + DN 최종 1단계에 지도 확산 정제기(변형 A)를 붙여 미세 조정.
#   설계·사전 등록 docs/nusc_dn_mapdiff_20261130.md. 기존 두 클래스는 한 줄도 바꾸지 않고 다중 상속으로만 합친다.
#
# [MRO] SparseOneDecoderDNMapDiff → SparseOneDecoderMapDiff → SparseOneDecoderDN → SparseOneDecoder
#   - forward : MapDiff.forward → DN.forward(학습 때 DN 쿼리를 부모 forward 안 _stream_group_exit 에서 계산) → 부모.
#               학습: DN 결과가 det_output["dn"] 에 실린 뒤 MapDiff 가 정제기 문맥만 저장(출력 그대로).
#               평가: DN 은 꺼지고(학습 전용) MapDiff 가 마지막 층 지도 예측만 정제(관문과 같음).
#   - loss    : MapDiff.loss → DN.loss → 부모.loss(정합 → 주 손실) → DN 손실 추가 → 정제기 손실 추가.
#               정제기의 난수 소비(잡음 GT)는 DN·주 손실 계산이 끝난 뒤라 정합 쿼리 출력·주 손실·DN 손실은 정제기 유무와 비트 동일
#               (GPU 시험 tools/verify_mapdiff/test_dn_mapdiff_gpu.py 가 확인).
#   - 시간 은행은 부모 forward 안에서 정제 전 값으로 저장(관문과 같음).
# [정제기 없는 체크포인트에서 시작] MapDiff._load_from_state_dict 는 정제기 키가 하나라도 없으면 멈춘다(평가 안전장치, 관문 검토 SHOULD-4).
#   미세 조정의 시작 가중치(언어 + DN 1단계 EMA)는 정제기 키가 '전부' 없다. map_refiner_fresh_init=True 일 때만
#   "정제기 키 전부 없음" 을 허용하고 정제기는 init_weights 값(정제량 머리·언어 게이트 0)으로 둔다. 일부만 있으면 여전히 멈춘다.
#   이 값은 미세 조정 학습 config 에만 둔다(평가·2단계·SFT config 에는 없음 — tools/verify_mapdiff/check_dn_mapdiff_configs.py 가 확인).
from mmdet.models import HEADS

from ..denoising.decoder_dn import SparseOneDecoderDN
from .decoder_mapdiff import SparseOneDecoderMapDiff

__all__ = ["SparseOneDecoderDNMapDiff"]


@HEADS.register_module()
class SparseOneDecoderDNMapDiff(SparseOneDecoderMapDiff, SparseOneDecoderDN):
    def __init__(self, map_refiner_fresh_init=False, **kwargs):
        super().__init__(**kwargs)
        if not self.dn_enabled:
            raise ValueError("SparseOneDecoderDNMapDiff: DN 이 꺼져 있다(DN 없는 정제기는 SparseOneDecoderMapDiff 를 쓴다)")
        self.map_refiner_fresh_init = bool(map_refiner_fresh_init)
        self.fresh_init_used = False   # 시험·기록용: 정제기 없는 체크포인트에서 시작했는지

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        want = [prefix + "map_refiner." + k for k in self.map_refiner.state_dict().keys()]
        have = [k for k in want if k in state_dict]
        if self.map_refiner_fresh_init and not have:
            # 정제기 키 전부 없음 + 허용 → MapDiff 의 검사만 건너뛰고(정제기는 init 값 유지) DN → 부모 → nn.Module 로드는 그대로.
            #   정제기 키는 mmcv load_checkpoint(strict=False) 의 missing_keys 로 기록된다.
            self.fresh_init_used = True
            SparseOneDecoderDN._load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                                                     missing_keys, unexpected_keys, error_msgs)
            return
        # 그 밖(키가 모두 있음 = 재개, 일부만 있음 = 오류, 허용 안 함 + 없음 = 오류)은 MapDiff 규칙 그대로
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)
