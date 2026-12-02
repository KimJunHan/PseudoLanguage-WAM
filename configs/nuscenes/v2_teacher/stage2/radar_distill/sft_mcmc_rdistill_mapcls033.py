# 수정(2026-11-24): 지도 분류 증류 0.33 갈래의 MCMC SFT — 새 config. ./sft_mcmc_rdistill.py 와 다른 것:
#   w_map_cls 0.02 → 0.33(2단계와 같은 증류), load_from = 이 갈래 2단계 EMA, 정답 = 그 2단계 EMA train 덤프로 같은 v2.3 인자로 만든 MCMC 정답.
_base_ = ["./sft_mcmc_rdistill.py"]
model = dict(distill_loss=dict(w_map_cls=0.33))
data = dict(train=dict(plan_sft_target_file="results/mcmc_sft/nuim_e3_rdistill_mapcls033_v23/targets_mcmc.npz"))
load_from = "./results/hipad_nusc_laq_v2_teacher_stage2_e3_nuim_rdistill_mapcls033/iter_35160_ema.pth"
run_name = "hipad_nusc_laq_v2_teacher_stage3_sft_mcmc_rdistill_mapcls033"
