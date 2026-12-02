# 수정(2026-12-02): 새 파일 — 사용자 결정(12-02) splat 재채점 통일. nuScenes 평가 config = test_e3_nuim + 공유 구현 디코더.
#   nuScenes 배포(--cfg-options rescore_mode=splat, 시드별 train 선택 σ_v 0.0·λ 1.0/0.5/1.0)와 비트 동일(cand = refer = temp_2hz).
#   λ 는 시드별 기록값을 그대로 쓴다: 시드 1 은 --cfg-options model.head.onedecoder_head.plan_decoder.splat_penalty=0.5 (재선택 없음).
_base_ = ["../nuscenes/v2_teacher/stage2/test_e3_nuim.py"]
custom_imports = dict(imports=["tools.plan_diffusion_map_register", "tools.splat_unify_register_20261202"], allow_failed_imports=False)   # 수정(2026-12-02)
model = dict(head=dict(onedecoder_head=dict(plan_decoder=dict(
    type="SparsePlanDecoderSplatUnified", splat_sigma_v=0.0, splat_penalty=1.0, cand_group=("temp", "2hz")))))   # 수정(2026-12-02)
