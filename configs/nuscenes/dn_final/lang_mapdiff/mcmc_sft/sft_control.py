# 수정(2026-11-30): 사용자 승인 "설계+학습 기동 승인"(11-30) — 새 파일. 대조 C MCMC SFT = ../../lang/mcmc_sft/sft_mcmc.py 와 정답 파일·시작 가중치·이름만 다르다.
_base_ = ["../../lang/mcmc_sft/sft_mcmc.py"]
data = dict(train=dict(plan_sft_target_file="results/mcmc_sft/dnfinal_lang_ftctl_v23/targets_mcmc.npz"))
load_from = "./results/hipad_nusc_dnfinal_lang_ftctl_stage2_final_ema.pth"
run_name = "hipad_nusc_dnfinal_lang_ftctl_stage3_sft_mcmc"
