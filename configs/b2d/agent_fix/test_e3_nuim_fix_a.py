# 수정(2026-11-30): 새 파일 — B2D 에이전트 수정 (a)(docs/b2d_agent_fix_20261130.md). 폐쇄루프 평가 config = test_e3_nuim + 계획 디코더 교체.
#   (a) rescore 충돌 대상에서 'others'(dirtdebris, 클래스 8) 제외. (b) 는 그림자 기록만(동작 불변). (c) 끔.
_base_ = ["../v2_teacher/stage2/test_e3_nuim.py"]
custom_imports = dict(imports=["tools.b2d_teacher_register", "tools.plan_diffusion_map_register",
                               "tools.b2d_rescore_fix_register_20261130"], allow_failed_imports=False)   # 수정(2026-11-30): 등록 모듈 추가
model = dict(head=dict(onedecoder_head=dict(plan_decoder=dict(
    type="SparsePlanDecoderRescoreFix", exclude_classes=[8], allcol_debounce=0, shadow_unavoidable=True))))   # 수정(2026-11-30)
