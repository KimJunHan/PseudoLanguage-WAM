# 수정(2026-12-02): B2D GRPO 시드 2 — 새 파일. full_s0.py 와 같은 변형 Full, 시드만 2(η 표집·데이터 순서). 사용자 12-02 시드 규약(B2D GRPO 3 시드).
# 수정(2026-12-02 17:3x): 미사용 — 사용자 "GRPO 형태 통일" 결정으로 구 레시피 시드 추가 취소(results/b2d_grpo_20261112/seeds_1202/ABANDONED.txt).
_base_ = ["./grpo_base.py"]
grpo = dict(variant="Full", seed=2)
