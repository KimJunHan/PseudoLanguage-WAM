# 수정(2026-12-03): 통합 C2 최종 MCMC SFT. 새 파일. = ../lang/mcmc_sft/sft_mcmc.py(현재 레시피) + 같은 디코더·C3-E;
#   정답 = 통합 2 단계 EMA 의 전체 train 덤프로 같은 v2.3 절차, 시작 = 통합 2 단계 최종 EMA. 시드는 --seed.
_base_ = ["../lang/mcmc_sft/sft_mcmc.py"]
custom_imports = dict(imports=["tools.plan_diffusion_map_register", "tools.c2_re_register"], allow_failed_imports=False)
model = dict(head=dict(onedecoder_head=dict(type="SparseOneDecoderDNC2RPE", det_denoising=dict(enabled=False), c2r=dict(level=2, w_occ=1.0, w_mf=1.0), c2rp=dict(w_mfe=1.0, lam_occ=1.0), c2re=dict(tau_prune=1.0, tau_split=0.6931471805599453, temp=0.03), plan_diffusion=dict(type="MapAlignedPlanTruncatedDiffusionE", e_floor=0.3))))
data = dict(train=dict(plan_sft_target_file="results/mcmc_sft/c2final_v23/targets_mcmc.npz"))
load_from = "./results/hipad_nusc_c2final_stage2_final_ema.pth"
run_name = "hipad_nusc_c2final_stage3_sft_mcmc"
