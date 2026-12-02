# 수정(2026-11-25): B2D GRPO 횡 항 v2 전용 설정 — 새 파일. 설계 docs/b2d_grpo_lateral_v2_20261125.md.
#   11-24 설정 configs/b2d/v2_teacher/grpo_lateral/grpo_base.py(무수정)를 그대로 상속하고 sel_spat_lat 만 더한다
#   (step·M·G·배치·lr·EMA·λ·시드·lat_d0·prog_sym 모두 같음).
#   sel_spat_lat = True: L_cls 목표의 48 모드 ξ=0 보상에 각 모드 spat-2m(조향 경로) 횡 계수 max(0, 1 − D_spat/lat_d0) 를 곱한다.
#   학습 루프: tools/b2d/grpo_lateral_v2/train_loop_lateral_v2.py (grpo dict 의 알 수 없는 키는 거부).
_base_ = ["../grpo_lateral/grpo_base.py"]
grpo = dict(sel_spat_lat=True)
