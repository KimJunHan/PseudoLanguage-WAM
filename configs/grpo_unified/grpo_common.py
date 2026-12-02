# 수정(2026-12-02): 통일 GRPO 공통 설정(NAVSIM·B2D 같은 값) — 새 파일. 설계·사전 등록 docs/grpo_unified_20261202.md.
#   알고리즘 = 그룹 RLOO(std 로 나누지 않음) + 정확 AR(1) 점수 손실(on-policy 1 회 갱신 → 비율 clip 없음), 기울기 노름 clip 1.0,
#   KL(μ‖μ_ref) 감시 전용(λ_KL 0), 고정 정칙화 = λ_BC 0.1 × MCMC SFT 정답, λ_cls 0.5, ρ 0.8, κ 0.5(두 기존 G1 이 모두 고른 값, 고정).
#   데이터셋별 값은 navsim/b2d 기반 파일에 두 개뿐: accum(= 그 모델 2단계 스트림 그룹 수, 모델 구조 값) 과 보상 정의(평가기 고유).
grpo = dict(
    variant="U", seed=0,
    steps=3000, M=4, G=8, micro_batch=8, workers=12,
    lr=1e-5, wd=1e-4, warmup=100, warmup_ratio=0.1, clip=1.0,
    ema_decay=0.99708, ema_ramp=137,
    lambda_bc=0.1, lambda_cls=0.5, rho=0.8, kappa=0.5,
    ckpt_interval=250, log_interval=10, monitor_interval=50,
    g3_start=250, g3_window=500, g3_stop_pp=0.05,
    bc_target="sft", score_workers=16,
)
