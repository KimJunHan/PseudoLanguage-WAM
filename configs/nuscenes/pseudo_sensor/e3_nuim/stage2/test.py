# 수정(2026-11-17): 사용자 지시 "언어 토큰이 LiDAR와 Radar 3D 정보를 생성하게 해야 한다" — 가상 센서 2단계 평가 config(변형 B).
#   평가 설정은 LaQ-AD 2단계 평가(../../../v2_teacher/stage2/test.py)와 같다. 절제 cfg-options 는 ../stage1/test.py 머리 주석 참조.
_base_ = ["./train.py"]
evaluation = dict(
    eval_mode=dict(with_det=True, with_tracking=True, with_map=True, with_motion=True,
                   with_planning=False, tracking_threshold=0.2, tracking_relink=True,
                   motion_threshhold=0.2),
)
