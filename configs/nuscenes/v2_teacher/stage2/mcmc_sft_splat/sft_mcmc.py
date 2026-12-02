# 수정(2026-11-12): 사용자 결정 "둘 다 차례로" 중 (B) — 인지 고정 없이 splat 학습(나·다)만 넣은 MCMC SFT(새 파일).
#   ../mcmc_sft/sft_mcmc.py(이전 최종 MCMC SFT, results/hipad_nusc_laq_v2_teacher_stage3_sft_mcmc_s{0,1,2} 저장 config 와 전개 결과 동일 확인)와
#   모델·데이터·손실·lr 2e-6 고정·7,032 micro-iter(2 에폭)·EMA(0.99251, ramp 53)·배치·FreezeParamsHook 없음이 같고 아래만 다르다.
#   (1) 나·다 블록 = ../train_e3_nuim_splat.py(= ../train_e3_nuim_frozen_percep_splat.py) 와 글자 그대로 같다
#       (상속 config 는 다른 base 의 변수를 읽을 수 없어 다시 적음; 같음은 체인 시작 전 검사).
#   (2) load_from = (B) 2단계 EMA, 정답 = 그 2단계 EMA 의 train 덤프로 같은 생성기·같은 인자(v2.3)로 다시 만든 파일.
#   (3) run_name 새 이름.
_base_ = ["../mcmc_sft/sft_mcmc.py"]

# 수정(2026-11-12): ../mcmc_sft_frozenpercep_splat/sft_mcmc.py 와 같은 나·다 블록(글자 그대로)
model = dict(head=dict(onedecoder_head=dict(
    plan_diffusion=dict(noise_mode="splat", splat_sigma=None),
    plan_splat_loss=dict(col_weight=1.0, bound_weight=1.0, dir_weight=0.5, dir_class_ids=(1,), bound_class_ids=(2,),
                         dir_sigma=1.75, dir_static_m=1.0, dim_scale=1.1),
)))

load_from = "./results/hipad_nusc_laq_v2_teacher_stage2_e3_nuim_splat/iter_35160_ema.pth"  # 수정(2026-11-12): (B) 2단계 EMA
data = dict(train=dict(plan_sft_target_file="results/mcmc_sft/nuim_e3_ema_splat_v23/targets_mcmc.npz"))  # 수정(2026-11-12): (B) 정답

run_name = "hipad_nusc_laq_v2_teacher_stage3_sft_mcmc_splat"  # 수정(2026-11-12): 새 실행 이름
