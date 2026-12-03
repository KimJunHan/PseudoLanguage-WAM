# 수정(2026-12-03): 새 파일 — T24 S1·L1 갈래(F+L 불채택 시): 원 test_e3_nuim + 디코더 S1L1('others' 제외 없음).
_base_ = ["../v2_teacher/stage2/test_e3_nuim.py"]
custom_imports = dict(imports=["tools.b2d_teacher_register", "tools.plan_diffusion_map_register",
                               "tools.b2d_rescore_fix_register_20261130", "tools.b2d_improve.b2d_s1_register_20261203",
                               "tools.b2d_improve.b2d_l1_register_20261203"], allow_failed_imports=False)
model = dict(head=dict(onedecoder_head=dict(plan_decoder=dict(
    type="SparsePlanDecoderS1L1", exclude_classes=[], allcol_debounce=0, shadow_unavoidable=True))))
