# 수정(2026-11-24): 자기 증류 갈래의 MCMC SFT — 새 config. 기준 = LaQ-AD 최종 MCMC SFT ../mcmc_sft/sft_mcmc.py(lr 2e-6, 7,032 iter).
#   다른 것: 같은 자기 증류(교사 = 언어 1단계 EMA, 가중치 ./train_e3_nuim_selfdistill.py 와 같음; 레이더 증류 SFT 가 2단계 증류를 SFT 에도
#   거는 것과 같은 규칙), load_from = 자기 증류 2단계 EMA, 정답 = 그 2단계 EMA train 덤프로 같은 v2.3 인자로 만든 MCMC 정답.
_base_ = ["../mcmc_sft/sft_mcmc.py"]
custom_imports = dict(imports=["tools.self_distill_register", "tools.plan_diffusion_map_register"], allow_failed_imports=False)
distill_teacher = dict(
    config="configs/nuscenes/v2_teacher/stage1/train_e3_nuim_ddp4.py",
    checkpoint="results/hipad_nusc_laq_v2_teacher_stage1_e3_nuim_ddp4/iter_43900_ema.pth",
    num_stream_groups=6,
)
distill_loss = dict(det_topk=100, map_topk=50, w_det_cls=0.66, w_det_box=0.45, w_map_cls=0.02, w_map_line=0.36,
                    gamma=2.0, map_closed_thr=[1.0, 0.5, 0.5], layers="all")
model = dict(type="LanguageSelfDistillSparseDetector", distill_teacher=distill_teacher, distill_loss=distill_loss)
data = dict(train=dict(plan_sft_target_file="results/mcmc_sft/nuim_e3_selfdistill_v23/targets_mcmc.npz"))
load_from = "./results/hipad_nusc_laq_v2_teacher_stage2_e3_nuim_selfdistill/iter_35160_ema.pth"
run_name = "hipad_nusc_laq_v2_teacher_stage3_sft_mcmc_selfdistill"
