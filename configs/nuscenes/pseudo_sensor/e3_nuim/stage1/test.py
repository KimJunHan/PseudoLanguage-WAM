# 수정(2026-11-17): 사용자 지시 "언어 토큰이 LiDAR와 Radar 3D 정보를 생성하게 해야 한다" — 가상 센서 1단계 평가 config.
#   ./train.py 상속, 평가 설정은 LaQ-AD 1단계 평가(../../../v2_teacher/stage1/test.py)와 같다. 평가 파이프라인은 LaQ-AD 와 같다(카메라 + 언어).
#   절제(평가 전용, --cfg-options): 게이트 ×0  model.head.onedecoder_head.qwen_token_attn.eval_gate_scale=0.0
#                                   가상 센서 토큰 빼기  model.pseudo_sensor.eval_kv_drop=pseudo
#                                   언어 토큰 빼기      model.pseudo_sensor.eval_kv_drop=language
_base_ = ["./train.py"]
evaluation = dict(
    eval_mode=dict(with_det=True, with_tracking=True, with_map=True, with_motion=False,
                   with_planning=False, tracking_threshold=0.2, tracking_relink=True,
                   motion_threshhold=0.2),
)
