# 수정(2026-11-27): 새 파일 — NAVSIM EPDMS ≥ 92 선택지 (3) "EPDMS 정렬 보상 GRPO"(사용자 승인 11-27 "진행하자", docs/navsim_epdms92_20261127.md §7).
#   ../grpo_safe_20261116/grpo_base.py(현재 최종 = 안전 가중 보상)와 같은 기반·하이퍼파라미터, 보상 가중만 공식 EPDMS 가중으로:
#   보상 = nc·dac·ddc·tlc × (5·ep + 5·ttc + 2·lk + 2·hc + 2·ec·v) / (14 + 2·v)  — navtest 공식 compute_final_scores 와 같은 식
#   (docs/grpo_navsim_safe_20261116.md §6 시험 C: 가중 (5,5,2,2,2)+EC 는 공식 식과 1e-15 이내 일치). 사전 고정, navtest·navhard 로 고르지 않음.
_base_ = ["../grpo_vz0_b32/grpo_base.py"]
grpo = dict(reward_weights=dict(ep=5.0, ttc=5.0, lk=2.0, hc=2.0, ec=2.0))
