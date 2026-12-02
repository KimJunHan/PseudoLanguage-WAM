# 수정(2026-11-24): 사용자 지시 "증류 헝가리안 정합의 분류 비용을 교사 확률 가중 합으로(지도·검출)" — 새 config(MCMC SFT, 7,032 iter).
#   ./sft_mcmc_rdistill.py 와 다른 것: (1) model.type = SoftMatchPerceptionDistillSparseDetector(가중치 0.66/0.45/0.02/0.36 그대로),
#   (2) load_from = 이 갈래 2단계 EMA(./train_e3_nuim_rdistill_softmatch.py 결과), 정답 = 그 2단계 EMA train 덤프로 같은 v2.3 인자로 만든 MCMC 정답.
_base_ = ["./sft_mcmc_rdistill.py"]
custom_imports = dict(imports=["tools.softmatch_distill_register", "tools.plan_diffusion_map_register"], allow_failed_imports=False)
model = dict(type="SoftMatchPerceptionDistillSparseDetector")
data = dict(train=dict(plan_sft_target_file="results/mcmc_sft/nuim_e3_rdistill_softmatch_v23/targets_mcmc.npz"))
load_from = "./results/hipad_nusc_laq_v2_teacher_stage2_e3_nuim_rdistill_softmatch/iter_35160_ema.pth"
run_name = "hipad_nusc_laq_v2_teacher_stage3_sft_mcmc_rdistill_softmatch"
