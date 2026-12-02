# 수정(2026-11-18): 새 파일 — 시드 2 추가(3 시드 평균, 사용자 승인 11-18). ./full_s0.py·./full_s1.py 와 같은 변형·기반(./grpo_base.py = 안전 가중 보상).
#   다른 점: seed=2(η 표집·데이터 순서만 바꿈) 그리고 workers=6(학습 데이터로더 워커 12 → 6, 사용자 지시: CPU 할당 포화 — 로더 워커 ≤ 6).
#   workers 는 결과에 영향이 없다: 모델은 eval() 이라 GridMask 가 꺼져 있고(train_loop.py 머리말·rollout.py:115), NAVSIM 증강은 결정적이며,
#   샘플러 순서는 workers 와 무관하다(rollout.build_rl_loader → builder.build_dataloader, sampler 는 seed 로만 정해짐). 처리 속도만 바뀐다.
_base_ = ["./grpo_base.py"]
grpo = dict(variant="Full", seed=2, workers=6)
