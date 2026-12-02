# 수정(2026-11-12): B2D GRPO 학습 루프(tools/b2d/grpo/train_loop.py) 전용 설정 — 새 파일(grpo dict 만). 설계 docs/b2d_grpo_20261112.md.
# 모델 config(MODEL_CFG = configs/b2d/v2_teacher/stage2/mcmc_sft/sft_mcmc.py)·시작 체크포인트(MCMC SFT 시드 0 EMA)·관문 산출물(κ, σ_ref, B0, μ_ref)은
#   여기 두지 않는다 — 체인 scripts/b2d/grpo_b2d_20261112.sh 가 넘긴다.
# 값은 사전 고정값(val 로 고르지 않음). 출처: NAVSIM configs/navsim/v2_teacher/grpo_vz0_b32/grpo_base.py(설계 v4.2 §2·§8·§9) 그대로,
#   배치만 B2D 2단계와 같게(8 × 누적 4 = 스트림 그룹 4, workers 12 — configs/b2d/v2_teacher/stage2/train_e3_nuim.py).
grpo = dict(
    variant="Full", seed=0,
    steps=3000, M=4, G=8, micro_batch=8, accum=4, workers=12,      # NAVSIM 3000 step·M4·G8; 배치 = B2D 2단계(8 × 4 = 32 프레임/step)
    lr=1e-5, wd=1e-4, warmup=100, warmup_ratio=0.1, clip=1.0,      # NAVSIM §9.7
    ema_decay=0.99708, ema_ramp=137,                               # NAVSIM §9.7
    lambda_bc=0.1, lambda_cls=0.5, rho=0.8,                        # NAVSIM §8, §2.1
    ckpt_interval=250, log_interval=10, monitor_interval=50,
    g3_start=250, g3_window=500, g3_stop_pp=0.05, g3_prog_drop=0.05,   # NAVSIM §9.8 (EPDMS −0.05 → B2D 진행 비율 −0.05)
    bc_target="sft",                                               # NAVSIM vz0_b32 U8: L_BC 목표 = MCMC SFT 정답
    score_workers=16,
)
