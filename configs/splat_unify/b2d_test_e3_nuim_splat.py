# 수정(2026-12-02): 새 파일 — 사용자 결정(12-02) 후보 재채점을 세 데이터셋 Gaussian splat 점유로 통일(docs/splat_unify_20261202.md).
#   B2D 개방 루프·폐쇄 루프 공통 평가 config = test_e3_nuim + 계획 디코더 교체(SparsePlanDecoderSplatUnified).
#   모드 선택: temp_2hz 48 후보에 공유 splat 점유 → 점수 argmax 모드 번호 하나를 모든 묶음(temp·spat·speed)에 적용.
#   정지 게이트(rescore_speed all_col)는 box 그대로(stop_gate="box"). σ_v·λ = 공유 값(nuScenes train 선택값, B2D 에서 다시 고르지 않음).
_base_ = ["../b2d/v2_teacher/stage2/test_e3_nuim.py"]
custom_imports = dict(imports=["tools.b2d_teacher_register", "tools.plan_diffusion_map_register",
                               "tools.splat_unify_register_20261202"], allow_failed_imports=False)   # 수정(2026-12-02): 등록 모듈 추가
model = dict(head=dict(onedecoder_head=dict(plan_decoder=dict(
    type="SparsePlanDecoderSplatUnified", splat_sigma_v=0.0, splat_penalty=1.0, cand_group=("temp", "2hz"), stop_gate="box"))))   # 수정(2026-12-02)
