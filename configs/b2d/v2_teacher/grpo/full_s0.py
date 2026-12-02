# 수정(2026-11-12): B2D GRPO 런 — 새 파일. 변형 Full, 시드 0(η 표집·데이터 순서만 바꿈). 체인 기본 RUNS 는 full_s0 하나(나머지는 대조용 선택).
_base_ = ["./grpo_base.py"]
grpo = dict(variant="Full", seed=0)
