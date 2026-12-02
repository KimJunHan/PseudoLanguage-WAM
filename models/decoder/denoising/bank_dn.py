# 수정(2026-11-26): 사용자 지시 "DN 관문" — 새 파일. 검출 InstanceBank + 시간 DN 캐시.
#   시간 DN 캐시(dn_metas)를 은행 속성으로 두고 reset() 에 넣었다 → (1) 은행이 초기화될 때(새 장면·배치 크기 변화) 함께 지워지고,
#   (2) 스트림 그룹 저장·복원(temporal_bank/stream_state.py, reset() 이 대입하는 속성 전부)에 자동으로 포함된다.
#   원본 Sparse4D 는 캐시를 sampler 에 두어 스트림 그룹·은행 초기화와 따로 놀았다(그룹이 섞이면 다른 시퀀스의 DN 이 들어옴).
#   [고침] 원본은 GT 없는 프레임에서 DN 캐시를 갱신하지 않아, 다음 프레임이 두 프레임 전 캐시를 한 프레임 간격의 자차 운동으로
#   투영했다. 여기서는 그 프레임에 캐시를 None 으로 지운다(decoder_dn.py).
import numpy as np
import torch

from mmcv.cnn.bricks.registry import PLUGIN_LAYERS

from ..temporal_bank.instance_bank import InstanceBank
from ...common.sync_free import to_device_async

__all__ = ["DNInstanceBank"]


@PLUGIN_LAYERS.register_module()
class DNInstanceBank(InstanceBank):
    def reset(self):
        # 명시 호출(super() 아님): stream_state.bank_state_keys 가 빈 기록 객체에 type(bank).reset(rec) 을 적용한다.
        InstanceBank.reset(self)
        self.dn_metas = None

    def get(self, batch_size, metas=None):
        had_cache = self.cached_anchor is not None and batch_size == self.cached_anchor.shape[0]
        prev_metas = self.metas
        out = super().get(batch_size, metas)   # 캐시가 없거나 배치가 다르면 reset() → dn_metas 도 None
        self.dn_time_interval = out[4]          # DN 정제층에 넘길 시간 간격(정합 쿼리와 같은 값)
        if self.dn_metas is not None:
            if not had_cache:
                raise RuntimeError("DNInstanceBank: 정합 캐시는 없는데 DN 캐시가 남아 있다")
            if self.dn_metas["anchor"].shape[0] != batch_size:
                raise RuntimeError("DNInstanceBank: DN 캐시 배치 크기가 다르다")
            if self.anchor_handler is None:
                raise RuntimeError("DNInstanceBank: anchor_handler 가 없으면 DN 캐시를 현재 좌표로 옮길 수 없다")
            # 부모 get 과 같은 식(같은 이전 metas·같은 dtype)으로 이전→현재 변환과 원시 시간 간격을 만든다.
            raw_dt = (metas["timestamp"] - prev_metas["timestamp"]).to(dtype=self.dn_metas["anchor"].dtype)
            T = to_device_async(
                np.stack([x["T_global_inv"] @ prev_metas["img_metas"][i]["T_global"] for i, x in enumerate(metas["img_metas"])]),
                self.dn_metas["anchor"].device, dtype=self.dn_metas["anchor"].dtype)
            a = self.dn_metas["anchor"]
            B, Gt, Kt, D = a.shape
            proj = self.anchor_handler.anchor_projection(a.flatten(1, 2), [T], time_intervals=[-raw_dt])[0]
            self.dn_metas = dict(self.dn_metas, anchor=proj.reshape(B, Gt, Kt, D))   # 새 dict(다른 그룹 저장본 불변)
        return out
