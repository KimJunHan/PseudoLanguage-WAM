# 수정(2026-11-30): 새 파일 — B2D 에이전트 수정 (a)+(c)(docs/b2d_agent_fix_20261130.md). test_e3_nuim + 계획 디코더 교체.
#   (a) 'others' 제외. (c) all_col 최근 9 틱(20 Hz, 0.45 s) 다수결 — 사전 등록 단일 값(220 기록 분석 F5 = 0.5 s 창에 맞춤, 격자 탐색 안 함).
_base_ = ["../v2_teacher/stage2/test_e3_nuim.py"]
custom_imports = dict(imports=["tools.b2d_teacher_register", "tools.plan_diffusion_map_register",
                               "tools.b2d_rescore_fix_register_20261130"], allow_failed_imports=False)   # 수정(2026-11-30): 등록 모듈 추가
model = dict(head=dict(onedecoder_head=dict(plan_decoder=dict(
    type="SparsePlanDecoderRescoreFix", exclude_classes=[8], allcol_debounce=9, shadow_unavoidable=True))))   # 수정(2026-11-30)
