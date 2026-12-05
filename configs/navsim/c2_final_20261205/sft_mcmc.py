# 수정(2026-12-05): NAVSIM 현 교사 C2 최종 MCMC SFT — 새 파일. = ../v2_teacher/stage2/mcmc_sft_vz0_b32/sft_mcmc.py(현재 레시피: 25,812 iter, lr 2e-6)
#   + 같은 C2-RPE·C3-E. 정답 = 이 사슬 2 단계 EMA 의 navtrain 덤프로 같은 절차(gen_mcmc_targets_navsim.py), 시작 = 2 단계 최종 EMA. 시드 0 만.
_base_ = ["../v2_teacher/stage2/mcmc_sft_vz0_b32/sft_mcmc.py"]
custom_imports = dict(imports=["tools.c2_navsim_register"], allow_failed_imports=False)
c2_geom = "results/ggs_20261201/teacher_geom_navtrain.npz"
c2_calib = "results/ggs_20261201/calib_teacher_geom.json"
model = dict(head=dict(onedecoder_head=dict(
    type="SparseOneDecoderDNC2RPENavsim",
    det_denoising=dict(enabled=False),
    c2r=dict(level=2, w_occ=1.0, w_mf=1.0, geom=c2_geom, calib=c2_calib),
    c2re=dict(tau_prune=1.0, tau_split=0.6931471805599453, temp=0.03),
    c2rp=dict(w_mfe=1.0, lam_occ=1.0, ego_status_dim=4),
    c2rp_navsim=dict(t_fut=8, norm_offset=(32.0, -1.0), norm_scale=(34.0, 24.0)),
    plan_diffusion=dict(type="MapAlignedPlanTruncatedDiffusionE", e_floor=0.3))))
data = dict(train=dict(plan_sft_target_file="results/mcmc_sft_navsim/c2final_20261205/targets_mcmc.npz"))
load_from = "./results/hipad_navsim_c2final_stage2_final_ema.pth"
run_name = "hipad_navsim_c2final_stage3_sft_mcmc"
