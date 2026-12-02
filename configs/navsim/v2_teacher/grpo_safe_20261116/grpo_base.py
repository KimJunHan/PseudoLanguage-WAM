# 수정(2026-11-16): 새 파일 — 안전·승차감 가중 보상 GRPO(사용자 승인 2026-11-16, docs/grpo_navsim_safe_20261116.md).
#   ../grpo_vz0_b32/grpo_base.py(최종 "full" 런 설정)를 그대로 상속하고 보상 가중 하나만 더한다(다른 값 전부 동일).
#   보상 = nc·dac·ddc·tlc × (5·ep + 10·ttc + 2·lk + 2·hc + 5·ec·v) / (19 + 5·v),  v = 직전 프레임(0.5 s 전) 배포 궤적이 있어 EC 가 정의되면 1.
#   공식 EPDMS 가중(5,5,2,2,2)에서 ttc 5→10, ec 2→5(사전 고정 원칙 — 문서 §2; navtest·navhard 로 고르지 않음).
_base_ = ["../grpo_vz0_b32/grpo_base.py"]
grpo = dict(reward_weights=dict(ep=5.0, ttc=10.0, lk=2.0, hc=2.0, ec=5.0))
