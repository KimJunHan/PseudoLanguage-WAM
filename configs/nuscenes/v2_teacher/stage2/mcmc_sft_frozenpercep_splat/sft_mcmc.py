# 수정(2026-11-10): 사용자 결정 "선택적 Gaussian splatting(가·나·다) 모두 적용" — 인지 고정 MCMC SFT(../mcmc_sft_frozenpercep/sft_mcmc.py) + 나·다.
#   ../mcmc_sft_frozenpercep/sft_mcmc.py 와 모델·데이터·손실·lr·일정·EMA·동결 훅이 같고 아래만 다르다.
#   (1) 나·다 설정 = ../train_e3_nuim_frozen_percep_splat.py 와 글자 그대로 같다(상속 config 는 다른 base 의 변수를 읽을 수 없어 다시 적음).
#   (2) load_from = splat 인지 고정 2단계 EMA, 정답 = 그 2단계 EMA 의 train 덤프로 같은 생성기·같은 인자(v2.3)로 다시 만든 파일.
_base_ = ["../mcmc_sft_frozenpercep/sft_mcmc.py"]

model = dict(head=dict(onedecoder_head=dict(
    plan_diffusion=dict(noise_mode="splat", splat_sigma=None),
    plan_splat_loss=dict(col_weight=1.0, bound_weight=1.0, dir_weight=0.5, dir_class_ids=(1,), bound_class_ids=(2,),
                         dir_sigma=1.75, dir_static_m=1.0, dim_scale=1.1),
)))

load_from = "./results/hipad_nusc_laq_v2_teacher_stage2_e3_nuim_frozenpercep_splat/iter_35160_ema.pth"
data = dict(train=dict(plan_sft_target_file="results/mcmc_sft/nuim_e3_ema_frozenpercep_splat_v23/targets_mcmc.npz"))

run_name = "hipad_nusc_laq_v2_teacher_stage3_sft_mcmc_frozenpercep_splat"
