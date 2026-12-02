# 수정(2026-12-02): 새 파일 — σ_ref 측정용(NAVSIM G2-5 는 B1 변형으로 γ 를 쟀다: results/grpo_navsim_vz0_b32_20261112/gates/sigma_ref.json).
_base_ = ["./grpo_base.py"]
grpo = dict(variant="B1", seed=0)
