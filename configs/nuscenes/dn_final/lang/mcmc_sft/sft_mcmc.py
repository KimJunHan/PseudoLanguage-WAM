# 수정(2026-11-27): 사용자 승인 "nuScenes DN 최종 학습" — 새 파일. 언어 + DN MCMC SFT = LaQ-AD 최종 MCMC SFT
#   ../../../v2_teacher/stage2/mcmc_sft/sft_mcmc.py(1 GPU × 8 × 누적 6, 7,032 iter, lr 2e-6 고정, EMA)와 같고
#   정답 파일(언어 + DN 2단계 EMA 로 같은 v2.3 절차로 새로 만든 것)·시작 가중치·실행 이름만 다르다. 시드는 --seed 로.
_base_ = ["../../../v2_teacher/stage2/mcmc_sft/sft_mcmc.py"]
data = dict(train=dict(plan_sft_target_file="results/mcmc_sft/dnfinal_lang_v23/targets_mcmc.npz"))
load_from = "./results/hipad_nusc_dnfinal_lang_stage2_final_ema.pth"
run_name = "hipad_nusc_dnfinal_lang_stage3_sft_mcmc"
