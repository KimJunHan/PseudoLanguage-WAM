# 수정(2026-11-09): NAVSIM 1단계 vz0 런(train_e3_nuim_ddp2_gtfilt_vz0.py)의 navtest 평가 config.
#   ./test_e3_nuim.py 와 같은 평가 설정(test 파이프라인·평가 GT 불변)에 모델 구조만 학습 config 와 맞춘다.
_base_ = ["./test_e3_nuim.py"]
model = dict(head=dict(onedecoder_head=dict(
    det_refine_layer=dict(vz_mode="zero"),
    det_anchor_encoder=dict(vel_dims=2),
)))
evaluation = dict(jsonfile_prefix="evaluation/hipad_navsim_laq_v2_teacher_stage1_e3_nuim_ddp2_gtfilt_vz0")
