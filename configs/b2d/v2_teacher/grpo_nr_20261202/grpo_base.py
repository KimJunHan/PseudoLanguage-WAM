# 수정(2026-12-02): 새 파일 — B2D GRPO = NAVSIM safe 레시피(사용자 규칙 12-02 18시 "모든 모델의 학습 및 평가는 NAVSIM 을 기준으로").
#   설계·사전 등록 docs/b2d_grpo_navsimrecipe_20261202.md. 학습 루프 tools/b2d/grpo_nr/train_loop_nr.py.
#   값은 configs/navsim/v2_teacher/grpo_safe_20261116/grpo_base.py(← grpo_vz0_b32/grpo_base.py)와 같다. 다른 것은 구조 값 2 개뿐:
#     accum 6 → 4 (B2D 2단계 스트림 그룹 4 — 디코더 num_stream_groups 와 같아야 함),
#     g3_ep_drop → g3_prog_drop (G3 감시의 진행 지표 이름: NAVSIM EP ↔ B2D 진행 비율, 값 0.05 같음).
#   κ·σ_ref·G0 커널·B0·μ_ref 는 관문 산출물(체인이 넘김) — NAVSIM 과 같은 G1·G2-5·G0 규칙으로 B2D 에서 잰다.
grpo = dict(
    variant="Full", seed=0,
    steps=3000, M=4, G=8, micro_batch=8, accum=4, workers=12,
    lr=1e-5, wd=1e-4, warmup=100, warmup_ratio=0.1, clip=1.0,
    ema_decay=0.99708, ema_ramp=137,
    lambda_bc=0.1, lambda_cls=0.5, rho=0.8,
    ckpt_interval=250, log_interval=10, monitor_interval=50,
    g3_start=250, g3_window=500, g3_stop_pp=0.05, g3_prog_drop=0.05,
    bc_target="sft",
    score_workers=16,
    reward_weights=dict(ep=5.0, ttc=10.0, lk=2.0, hc=2.0, ec=5.0),   # NAVSIM safe 가중 그대로
)
