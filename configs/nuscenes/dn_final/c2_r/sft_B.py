# 수정(2026-12-03): C2-RP 계획 관문의 기준(현재 모델) MCMC SFT — 현재 레시피 ../lang/mcmc_sft/sft_mcmc.py 와 같고
#   (1) 학습 표본 = 525 장면(판정 175 장면 제외), (2) 정답 = 시드별 2 단계 EMA 의 525 장면 train 덤프로 같은 v2.3 절차로 만든 파일,
#   (3) 시작 가중치 = 시드별 2 단계 EMA 만 다르다(2·3 은 스크립트가 --cfg-options 로 준다; 여기 값이 남으면 바로 실패하도록 없는 경로). 새 파일.
_base_ = ["../lang/mcmc_sft/sft_mcmc.py"]
data = dict(train=dict(ann_file="results/nusc_trainsub/stride4/nuscenes_infos_train_excl_s4.pkl",
                       plan_sft_target_file="SET_BY_SCRIPT/targets_mcmc.npz"))
load_from = "SET_BY_SCRIPT/stage2_ema.pth"
run_name = "c2_rp_sft_B"
