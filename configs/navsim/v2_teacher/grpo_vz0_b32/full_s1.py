# 수정(2026-11-12): 새 파일 — ../grpo/full_s1.py 복사본(내용 동일, _base_ 는 이 폴더의 grpo_base.py = bc_target "sft").
# 수정(2026-11-09): C3 GRPO §10 사전 등록 런 — 신규 파일. 변형 Full, 시드 1(η 표집·데이터 순서만 바꿈).
_base_ = ["./grpo_base.py"]
grpo = dict(variant="Full", seed=1)
