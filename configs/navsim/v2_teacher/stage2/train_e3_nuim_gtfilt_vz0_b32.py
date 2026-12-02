# 수정(2026-11-09): NAVSIM 2단계 — 1단계 vz0_b32 런(../stage1/train_e3_nuim_ddp2_gtfilt_vz0_b32.py)의 EMA 에서 시작. 레시피는 ./train_e3_nuim_gtfilt_vz0.py 그대로,
#   load_from·이름만 다름(1단계 마지막 iter = 43,551; 모델 구조 vz0 와 같음).
#   평가 짝 = stage{1,2}/test_e3_nuim_gtfilt_vz0_b32.py(vz0 평가 config + 출력 이름만 _b32; with_cp·BN momentum 은 평가에 영향 없음).
_base_ = ["./train_e3_nuim_gtfilt_vz0.py"]
load_from = "./results/hipad_navsim_laq_v2_teacher_stage1_e3_nuim_ddp2_gtfilt_vz0_b32/iter_43551_ema.pth"
run_name = "hipad_navsim_laq_v2_teacher_stage2_e3_nuim_gtfilt_vz0_b32"
evaluation = dict(jsonfile_prefix="evaluation/hipad_navsim_laq_v2_teacher_stage2_e3_nuim_gtfilt_vz0_b32")
