# 수정(2026-12-03): 새 파일 — B2D 개선 S1(속도 재채점 지평 수정, docs/b2d_improve_prereg_20261203.md §3.1, 사용자 승인 12-03 "계선안대로하자").
#   원본 plan_decoder.py·12-02 SparsePlanDecoderRescoreFix 는 고치지 않는다. 하위 클래스를 새 이름으로 등록해 config 의 plan_decoder.type 만 바꾼다.
#   디코더는 학습 매개변수가 없다 → state_dict 무관, 학습 경로 무영향.
"""SparsePlanDecoderS1 — rescore_speed 의 충돌 판정을 speed_5hz 두 점(0.6/1.2 s) 근사에서 speed_2hz 6 점(0.5…3.0 s) 전체로 바꾼다.

근거(docs/b2d_closedloop_improve_plan_20261203.md §2.1): 원 판정은 고른 모드의 속도 구간 3 개(정지/저속/고속)를
0.6·1.2 s 두 점에서만 운동 예측 0.5·1.0 s 와 비교한다(원본 주석 'approxmite'). 교차로 교차 차량처럼 1.2 s 뒤에 겹치는 위험은 보지 못하고
늦게 제동한다(차량 충돌 6.36 DS 점 중 교차로 3.92).
같은 모드의 speed_2hz 구간 궤적(같은 속도 구간, 3 s)은 이미 디코더 출력에 있으므로 새 출력·학습 없이 지평만 넓힌다.

판정(배치 1):
  t_first[b] = 구간 b 의 2 Hz 궤적이 처음 충돌하는 시점 색인(0…5 = 0.5…3.0 s), 충돌 없으면 6.
  (1) 충돌 없는 구간이 있으면: 충돌 구간에 −999(원본과 같은 벌점 방식, 3 s 지평).
  (2) 모든 구간이 충돌: max_b t_first[b] ≥ IMMINENT(=2, 1.5 s)이면 그 구간(가장 늦게 충돌)만 남기고 나머지 −999, 궤적 0 강제 없음.
      max_b t_first[b] < 2(모든 구간이 1.0 s 안에 충돌 = 원 판정 지평과 같은 임박 충돌)이면 원본처럼 궤적 0(정지).
  → 임박 충돌의 정지 규칙은 원본과 같은 지평으로 두고, 1.5–3 s 위험만 '더 느린 구간 선호'로 반영한다. 고를 매개변수 없음
     (IMMINENT 는 원 판정 지평 1.2 s 를 2 Hz 격자에 옮긴 값).
상속: exclude_classes(F+L 의 'others' 제외)·그림자 기록은 RescoreFix 그대로. allcol_debounce 는 쓰지 않는다(0 만 허용).
그림자: fix_last 에 원 5 Hz 판정(all_col_raw5, 원 구간 선택)과 S1 판정(t_first, 결정)을 함께 남긴다.
"""
import importlib
import sys

import torch

_rf = importlib.import_module("tools.b2d_rescore_fix_register_20261130")   # config custom_imports 와 같은 모듈 이름(등록 중복 방지)
from mmdet.core.bbox.builder import BBOX_CODERS  # noqa: E402

IMMINENT = 2


@BBOX_CODERS.register_module()
class SparsePlanDecoderS1(_rf.SparsePlanDecoderRescoreFix):
    def __init__(self, **kwargs):
        if kwargs.get("allcol_debounce", 0):
            raise ValueError("S1 은 allcol_debounce 를 쓰지 않는다")
        # 수정(2026-12-03): 단일 모델 규칙 — nuScenes 배포 재채점(splat)에서도 같은 디코더 클래스를 쓸 수 있게 한다.
        #   RescoreFix 는 box 만 받으므로 box 로 생성한 뒤 splat 으로 되돌린다. splat 경로(rescore_splat)는 원본 그대로이고
        #   RescoreFix 의 box rescore 는 불리지 않으므로 exclude_classes 가 있으면 조용히 무효가 된다 → 그 경우는 오류.
        mode = kwargs.get("rescore_mode", "box")
        if mode == "splat":
            if tuple(kwargs.get("exclude_classes", ()) or ()):
                raise ValueError("splat 모드에서 exclude_classes 는 적용되지 않는다 — 빈 값만 허용")
            super().__init__(**dict(kwargs, rescore_mode="box"))
            if self.splat_sigma_v is None or self.splat_penalty is None:
                raise ValueError("rescore_mode='splat' 은 splat_sigma_v·splat_penalty 가 필요하다")
            self.rescore_mode = "splat"
            return
        super().__init__(**kwargs)

    def rescore_speed(self, speed_dict, det_output, motion_output):
        if "2hz" not in speed_dict or "5hz" not in speed_dict:
            raise NotImplementedError("S1 은 speed_5hz·speed_2hz 묶음이 모두 있어야 한다(B2D 다중 입도 앵커)")
        det_cls = det_output["classification"][-1].sigmoid()
        det_anchors = det_output["prediction"][-1]
        det_conf = det_cls.max(dim=-1).values
        labels = det_cls.argmax(dim=-1)
        motion_cls = motion_output["classification"][-1].sigmoid()
        motion_reg = motion_output["prediction"][-1].cumsum(-2)
        speed_cls = speed_dict[self.speed_refer[1]]["cls_preds"].permute(1, 0)   # (1, 3) — 원본과 같은 점수원
        if speed_cls.shape[0] != 1:
            raise NotImplementedError("S1 은 배치 1 전용")
        # 원 판정(그림자): 5 Hz 두 점 근사
        r5 = speed_dict["5hz"]["reg_preds"].unsqueeze(0)[:, :, [2, 5]]
        col5, overlap0 = self._collisions(r5, motion_cls, motion_reg[:, :, :, [0, 1]], det_anchors, det_conf, labels, 2, r5.shape[1])
        c5 = col5.flatten(2, -1).any(dim=-1)[0]                     # (3,)
        # S1 판정: 2 Hz 6 점
        r2 = speed_dict["2hz"]["reg_preds"].unsqueeze(0)            # (1, 3, 6, 2)
        T = r2.shape[2]
        col2, _ = self._collisions(r2, motion_cls, motion_reg, det_anchors, det_conf, labels, T, r2.shape[1])
        per_t = col2.any(dim=2).any(dim=2)[0]                       # (3, T) 구간 × 시점
        idx = torch.arange(T, device=per_t.device).expand_as(per_t)
        t_first = torch.where(per_t, idx, torch.full_like(idx, T)).min(dim=1).values   # (3,)
        colm = t_first < T
        zero = False
        if bool(colm.all()):
            best = int(torch.argmax(t_first))
            if int(t_first[best]) >= IMMINENT:
                colm = torch.ones_like(colm); colm[best] = False
                decision = "allcol_late_keep_latest"
            else:
                colm = torch.zeros_like(colm); zero = True
                decision = "allcol_imminent_zero"
        else:
            decision = "penalize_colliding" if bool(colm.any()) else "free"
        info = dict(all_col_raw5=bool(c5.all()), col5=[bool(v) for v in c5], t_first=[int(v) for v in t_first],
                    decision=decision, zero=zero)
        if self.shadow_unavoidable:
            info.update(n_overlap0=int(overlap0.sum()))
        speed_cls = speed_cls + colm[None].float() * -999
        z = torch.tensor([zero], device=speed_cls.device).float()
        for st in speed_dict:
            speed_dict[st]["cls_preds"] = speed_cls.permute(1, 0)
            speed_dict[st]["reg_preds"] = speed_dict[st]["reg_preds"] * (1 - z)
        self.fix_last = info
        return speed_dict
