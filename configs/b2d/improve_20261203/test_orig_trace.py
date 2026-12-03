# 수정(2026-12-03): 새 파일 — T24 기준 갈래(F+L 불채택 시): 원 test_e3_nuim 과 출력 동일(RescoreFix 모두 끔 = 원본, 11-30 T1 비트 동일 시험),
#   디코더만 계측용 FixTrace.
_base_ = ["../v2_teacher/stage2/test_e3_nuim.py"]
custom_imports = dict(imports=["tools.b2d_teacher_register", "tools.plan_diffusion_map_register",
                               "tools.b2d_rescore_fix_register_20261130", "tools.b2d_improve.b2d_s1_register_20261203",
                               "tools.b2d_improve.b2d_l1_register_20261203"], allow_failed_imports=False)
model = dict(head=dict(onedecoder_head=dict(plan_decoder=dict(
    type="SparsePlanDecoderFixTrace", exclude_classes=[], allcol_debounce=0, shadow_unavoidable=True))))
