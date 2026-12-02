# 수정(2026-12-02): 사용자 결정(12-02) "후보 재채점을 세 데이터셋 모두 Gaussian splat 점유로 통일" — 새 파일(기존 소스 무수정).
#   원본 models/head/motion_planning/plan_decoder.py(SparsePlanDecoder)는 고치지 않는다. 하위 클래스를 새 이름으로 등록하고
#   config 의 custom_imports 로 불러 plan_decoder.type 만 바꾼다(디코더는 매개변수 없음 → state_dict 무관, 학습 경로 무영향).
"""SparsePlanDecoderSplatUnified — 세 데이터셋 공통 모드 선택(문서 docs/splat_unify_20261202.md).

모드 선택(select):
  ① 명령 선택(원본과 같음) ② 후보 묶음 cand_group(기본 ("temp","2hz"))의 M 개 궤적에 공유 splat 점유 P_m 을 계산
     (models/common/splat_rescore_shared.py — 세 데이터셋 단일 구현) ③ 점수 s_m = log σ(z_m) + λ log(1 − P_m) 의 argmax 로
  **모드 번호 하나**를 고르고 ④ 그 번호를 모든 앵커 묶음(temp·spat·speed)에 적용한다.
  원본과의 차이: 원본은 ②의 재채점 점수를 cand 묶음에만 쓰고 argmax 는 anchor_refer 묶음 cls 에서 한다.
  nuScenes·NAVSIM(anchor_refer = cand = temp 2hz)에서는 두 방식이 같은 텐서라 결과가 원본 rescore_mode="splat" 와 비트 동일하다.
  B2D(anchor_refer = spat 2m)에서는 원본이 재채점을 모드 선택에 전달하지 못했다(감사 docs/navsim_reference_alignment_20261202.md §1-2).
  B2D 의 temp·spat 묶음 cls 는 같은 plan_cls_branch(align_query) 출력이라(plan_refine.py) 후보 번호 m 이 모든 묶음에서 같은 모드다.
정지 게이트(decode → rescore_speed, B2D 속도 묶음 전용): stop_gate="box" — 원본 box 재채점 all_col(모든 속도 모드 충돌이면 0 궤적)을
  그대로 둔다. splat 은 정의상 all_col 이 없어(모든 모드가 겹쳐도 상대 순위가 남음) 정지 게이트를 대신할 수 없다 → 게이트는 box 로 남는다(문서 명시).
  부모의 rescore_mode 는 "box" 로 고정된다(부모 rescore_speed 가 box 경로를 쓰도록). 다른 값을 넘기면 오류.
"""
import importlib
import sys

import torch

_base = "mmdet3d_plugin" if ("mmdet3d_plugin" in sys.modules and "projects.mmdet3d_plugin" not in sys.modules) \
    else "projects.mmdet3d_plugin"
_pd = importlib.import_module(_base + ".models.head.motion_planning.plan_decoder")
_sh = importlib.import_module(_base + ".models.common.splat_rescore_shared")

from mmdet.core.bbox.builder import BBOX_CODERS  # noqa: E402

SparsePlanDecoder = _pd.SparsePlanDecoder


@BBOX_CODERS.register_module()
class SparsePlanDecoderSplatUnified(SparsePlanDecoder):
    def __init__(self, splat_sigma_v=None, splat_penalty=None, cand_group=("temp", "2hz"), stop_gate="box", **kwargs):
        rm = kwargs.pop("rescore_mode", "box")
        if rm != "box":
            raise ValueError("SparsePlanDecoderSplatUnified 는 부모 rescore_mode='box' 고정(정지 게이트용). splat 은 이 클래스가 직접 한다")
        super().__init__(rescore_mode="box", **kwargs)
        if splat_sigma_v is None or splat_penalty is None:
            raise ValueError("splat_sigma_v·splat_penalty 필요(공유 값 σ_v 0.0·λ 1.0, nuScenes 배포는 시드별 기록값)")
        if stop_gate != "box":
            raise NotImplementedError("stop_gate 는 'box' 만(문서 §3)")
        self.sel_sigma_v = float(splat_sigma_v)
        self.sel_penalty = float(splat_penalty)
        self.cand_group = tuple(cand_group)
        if self.cand_group not in [tuple(a) for a in self.anchor_types]:
            raise ValueError(f"cand_group {self.cand_group} 가 anchor_types 에 없다")
        self.sel_dt = _sh.hz_to_dt(self.cand_group)
        self.stop_gate = stop_gate
        self._splat_last_P = None
        self._sel_last = None

    def splat_occupancy(self, plan_reg, motion_cls, motion_reg, det_anchors, det_confidence):
        return _sh.splat_occupancy(plan_reg, motion_cls, motion_reg, det_anchors, det_confidence,
                                   ego_size=self.ego_size, ego_start_yaw=self.ego_start_yaw, ego_offset=self.rescore_ego_offset,
                                   dt=self.sel_dt, sigma_v=self.sel_sigma_v, score_thresh=_sh.SHARED["score_thresh"],
                                   static_dis_thresh=_sh.SHARED["static_dis_thresh"], dim_scale=_sh.SHARED["dim_scale"])

    def select(self, ego_output, det_output, motion_output, cls_preds, reg_preds, data):
        has = len(det_output["prediction"]) > 0 and len(motion_output["prediction"]) > 0
        if has:
            det_classification = det_output["classification"][-1].sigmoid()
            det_anchors = det_output["prediction"][-1]
            det_confidence = det_classification.max(dim=-1).values
            motion_cls = motion_output["classification"][-1].sigmoid()
            motion_reg = motion_output["prediction"][-1].cumsum(-2)

        bs, fut_cmd, fut_mode = cls_preds[0].shape
        bs_indices = torch.arange(bs, device=cls_preds[0].device)
        cmd = data['gt_ego_fut_cmd'].argmax(dim=-1) if fut_cmd > 1 else 0
        for i in range(self.num_group):
            cls_preds[i] = cls_preds[i][bs_indices, cmd]
            reg_preds[i] = reg_preds[i][bs_indices, cmd]

        cand = [tuple(a) for a in self.anchor_types].index(self.cand_group)
        Pm = None
        if self.with_rescore and has:
            Pm, _ = self.splat_occupancy(reg_preds[cand], motion_cls, motion_reg, det_anchors, det_confidence)
            cls_preds[cand] = _sh.splat_score(cls_preds[cand], Pm, self.sel_penalty)
            self._splat_last_P = Pm.detach()
        score = cls_preds[cand]

        _ref = self.anchor_types.index(self.anchor_refer)
        self._vis_modes = (reg_preds[_ref].detach(), score.detach())   # 시각화용(지표 무관): refer 궤적 + 선택에 쓴 점수

        mode_idx = score.argmax(dim=-1)                                 # 모드 번호 하나 → 모든 묶음
        # 진단(값 무관): 원본 규칙의 선택 = refer 묶음 cls argmax(B2D 에서는 원시 점수 = 현 배포 선택)
        self._sel_last = dict(mode=mode_idx.detach().cpu(), P=None if Pm is None else Pm.detach().cpu(),
                              refer_argmax=cls_preds[_ref].argmax(dim=-1).detach().cpu())
        for i in range(self.num_group):
            cls_preds[i] = cls_preds[i][bs_indices, mode_idx]
            reg_preds[i] = reg_preds[i][bs_indices, mode_idx]
        return cls_preds, reg_preds
