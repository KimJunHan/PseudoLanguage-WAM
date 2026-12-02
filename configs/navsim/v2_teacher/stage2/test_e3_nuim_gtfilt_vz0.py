# 수정(2026-11-09): NAVSIM 2단계 vz0 런의 navtest 평가 config. ./test_e3_nuim.py 평가 설정 + 같은 두 줄 override.
_base_ = ["./test_e3_nuim.py"]
model = dict(head=dict(onedecoder_head=dict(
    det_refine_layer=dict(vz_mode="zero"),
    det_anchor_encoder=dict(vel_dims=2),
)))
evaluation = dict(jsonfile_prefix="evaluation/hipad_navsim_laq_v2_teacher_stage2_e3_nuim_gtfilt_vz0")
