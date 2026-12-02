# 수정(2026-11-12): B2D MCMC SFT 준비(기동 전) — 새 파일. 군 randc: 정답 = tools/mcmc_sft/gen_mcmc_targets_b2d.py 의 targets_randc.npz
#   (같은 제안·10 단계, 수용 = 1[x' ∈ C] 만(밀도 없음) — 목표 흐리기 효과 분리용 대조군).
_base_ = ["./sft_target_base.py"]
data = dict(train=dict(plan_sft_target_file="results/mcmc_sft_b2d/s2e3nuim_ema_v1/targets_randc.npz"))
evaluation = dict(jsonfile_prefix="evaluation/hipad_b2d_laq_v2_teacher_stage3_sft_randc")
run_name = "hipad_b2d_laq_v2_teacher_stage3_sft_randc"
