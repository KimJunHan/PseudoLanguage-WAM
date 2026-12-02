# 수정(2026-11-27): 새 파일 — EPDMS 정렬 보상 GRPO 시드 0. ../grpo_safe_20261116/full_s0.py 와 같은 변형·시드, 기반만 ./grpo_base.py(공식 가중).
#   workers=4: 학습 데이터로더 워커만(CPU 포화 대응). 결과 무관 근거 = ../grpo_safe_20261116/full_s2.py 머리말(eval() 모델·결정적 증강·시드로만 정해지는 샘플러).
_base_ = ["./grpo_base.py"]
grpo = dict(variant="Full", seed=0, workers=4)
