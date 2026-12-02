# 수정(2026-11-09): NAVSIM 1단계 vz0_b32 런의 navtest 평가 config — ./test_e3_nuim_gtfilt_vz0.py 와 같고(모델 구조·평가 GT 불변) 평가 출력 이름만 _b32 로 분리.
_base_ = ["./test_e3_nuim_gtfilt_vz0.py"]
evaluation = dict(jsonfile_prefix="evaluation/hipad_navsim_laq_v2_teacher_stage1_e3_nuim_ddp2_gtfilt_vz0_b32")
