# 수정(2026-11-09): NAVSIM 2단계 — 1단계 vz0 EMA 에서 시작. gtfilt 2단계 레시피 그대로 + 같은 두 줄 override.
_base_ = ["./train_e3_nuim_gtfilt.py"]
model = dict(head=dict(onedecoder_head=dict(
    det_refine_layer=dict(vz_mode="zero"),
    det_anchor_encoder=dict(vel_dims=2),
)))
load_from = "./results/hipad_navsim_laq_v2_teacher_stage1_e3_nuim_ddp2_gtfilt_vz0/iter_87102_ema.pth"
run_name = "hipad_navsim_laq_v2_teacher_stage2_e3_nuim_gtfilt_vz0"
evaluation = dict(jsonfile_prefix="evaluation/hipad_navsim_laq_v2_teacher_stage2_e3_nuim_gtfilt_vz0")
