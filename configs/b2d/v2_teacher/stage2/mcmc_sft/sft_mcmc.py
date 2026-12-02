# 수정(2026-11-12): B2D MCMC SFT 준비(기동 전) — 새 파일. 군 mcmc: 정답 = tools/mcmc_sft/gen_mcmc_targets_b2d.py 의 targets_mcmc.npz
#   (MH 체인 최종 상태 x*, N=10, ε=0.5 m, C = L2·B2D 평가기 충돌·후진 금지).
_base_ = ["./sft_target_base.py"]
data = dict(train=dict(plan_sft_target_file="results/mcmc_sft_b2d/s2e3nuim_ema_v1/targets_mcmc.npz"))
evaluation = dict(jsonfile_prefix="evaluation/hipad_b2d_laq_v2_teacher_stage3_sft_mcmc")
run_name = "hipad_b2d_laq_v2_teacher_stage3_sft_mcmc"
