# 수정(2026-11-24): B2D GRPO 횡 항 런 — 새 파일. 변형 Full, 시드 0(기존 configs/b2d/v2_teacher/grpo/full_s0.py 와 같은 변형·시드).
_base_ = ["./grpo_base.py"]
grpo = dict(variant="Full", seed=0)
