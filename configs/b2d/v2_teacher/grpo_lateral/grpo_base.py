# 수정(2026-11-24): B2D GRPO + GT 경로 횡 이탈 보상 항 + 대칭 진행 항 전용 설정 — 새 파일. 설계 docs/b2d_grpo_lateral_20261124.md.
#   기존 configs/b2d/v2_teacher/grpo/grpo_base.py(무수정)를 그대로 상속하고 lat_d0·prog_sym 만 더한다(step·M·G·배치·lr·EMA·λ·시드 모두 같음).
#   lat_d0 = 1.0 m: 평균 횡 이탈 1 m 에서 보상 0 = 새 충돌 1 건과 같은 비용(사전 규칙, val·평가 경로로 고르지 않음).
#   prog_sym = True: 진행 비 ρ > 1(지나침)이면 진행 점수 max(0, 2 − ρ) — 2 배 지나침 = 진행 0(대칭 규칙, 검토 B 의 끝점 비 근거).
#   학습 루프: tools/b2d/grpo_lateral/train_loop_lateral.py (grpo dict 의 알 수 없는 키는 거부).
_base_ = ["../grpo/grpo_base.py"]
grpo = dict(lat_d0=1.0, prog_sym=True)
