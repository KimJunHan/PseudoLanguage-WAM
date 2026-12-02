# 수정(2026-12-01): 사용자 승인 "고칠 후보 A 진행" — 새 파일. 관문(H2 확정) 통과 시에만 사용.
#   ../../../v2_teacher/stage2/mcmc_sft/sft_mcmc.py(언어 최종 MCMC SFT, 1 GPU × 8 × 누적 6, 7,032 iter, lr 2e-6, EMA)와 같고
#   정답 파일(G=6 2단계 EMA 로 같은 v2.3 절차)·시작 가중치·실행 이름만 다르다. 시드는 --seed 로.
_base_ = ["../../../v2_teacher/stage2/mcmc_sft/sft_mcmc.py"]
data = dict(train=dict(plan_sft_target_file="results/mcmc_sft/dnfinal_lang_g6_v23/targets_mcmc.npz"))
load_from = "./results/hipad_nusc_dnfinal_lang_g6_stage2_final_ema.pth"
run_name = "hipad_nusc_dnfinal_lang_g6_stage3_sft_mcmc"
