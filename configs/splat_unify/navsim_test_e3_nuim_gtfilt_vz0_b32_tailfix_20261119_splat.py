# 수정(2026-12-02): 새 파일 — 사용자 결정(12-02) 후보 재채점을 세 데이터셋 Gaussian splat 점유로 통일(docs/splat_unify_20261202.md).
#   NAVSIM 평가·덤프 config = test_e3_nuim_gtfilt_vz0_b32_tailfix_20261119 + 계획 디코더 교체(SparsePlanDecoderSplatUnified, box → splat).
#   NAVSIM 은 cand = refer = temp_2hz 라 원본 rescore_mode="splat" 과 비트 동일(tools/splat_unify/parity.py). σ_v·λ = 공유 값(NAVSIM 에서 고르지 않음).
#   주의: 이 config 로 만든 덤프의 resc16 은 −999 표시가 없다(splat 점수) → veto16 은 전부 False(nuScenes 와 같음). 선택 스택은 tune 에서 다시 맞춘다.
_base_ = ["../navsim/v2_teacher/stage2/test_e3_nuim_gtfilt_vz0_b32_tailfix_20261119.py"]
custom_imports = dict(imports=["tools.navsim_v2_teacher_register", "tools.plan_diffusion_map_register",
                               "tools.splat_unify_register_20261202"], allow_failed_imports=False)   # 수정(2026-12-02): 등록 모듈 추가
model = dict(head=dict(onedecoder_head=dict(plan_decoder=dict(
    type="SparsePlanDecoderSplatUnified", splat_sigma_v=0.0, splat_penalty=1.0, cand_group=("temp", "2hz")))))   # 수정(2026-12-02)
