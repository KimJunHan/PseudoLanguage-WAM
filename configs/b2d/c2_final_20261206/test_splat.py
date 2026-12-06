# 수정(2026-12-06): B2D 통합 C2 최종 — 최종 개방 루프 평가 config(현 B2D 배포 선택 규약과 같음). 새 파일.
#   = ./test.py(C2-RPE·C3-E, 현행 순차 규약) + 계획 디코더 SparsePlanDecoderSplatUnified(σ_v 0.0·λ 1.0·후보 묶음 temp 2hz·정지 게이트 box;
#   configs/splat_unify/b2d_test_e3_nuim_splat.py 와 같은 값 — docs/b2d_splat_select_prereg_20261202.md 에서 채택된 현 배포 선택, 고르지 않음).
#   C2 미래 점유 재채점(디코더 eval 경로) 뒤에 splat 선택이 이어진다(nuScenes C2 최종과 같은 순서). MCMC 덤프는 ./test.py(현행 B2D 덤프 절차, box) 로 한다.
_base_ = ["./test.py"]
custom_imports = dict(imports=["tools.c2_b2d_register", "tools.splat_unify_register_20261202"], allow_failed_imports=False)
model = dict(head=dict(onedecoder_head=dict(plan_decoder=dict(
    type="SparsePlanDecoderSplatUnified", splat_sigma_v=0.0, splat_penalty=1.0, cand_group=("temp", "2hz"), stop_gate="box"))))
