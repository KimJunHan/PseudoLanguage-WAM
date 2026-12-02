# 수정(2026-11-17): 사용자 결정 "option B" — ./train.py(LiDAR 토큰, E3 + nuImages) 1단계 평가 config.
#   평가 설정은 LaQ-AD 최종 1단계 평가 ../../../v2_teacher/stage1/test_e3_nuim_ddp4.py(→ test_e3_ddp4.py → test.py)와 같다.
_base_ = ["./train.py"]
evaluation = dict(
    eval_mode=dict(with_det=True, with_tracking=True, with_map=True, with_motion=False,
                   with_planning=False, tracking_threshold=0.2, tracking_relink=True,
                   motion_threshhold=0.2),
)
