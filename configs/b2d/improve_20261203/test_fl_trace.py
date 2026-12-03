# 수정(2026-12-03): 새 파일 — T24 기준 갈래(F+L 채택 시): fix_a 와 출력 동일, 디코더만 계측용 FixTrace(재채점 입력 보관).
_base_ = ["../agent_fix/test_e3_nuim_fix_a.py"]
custom_imports = dict(imports=["tools.b2d_teacher_register", "tools.plan_diffusion_map_register",
                               "tools.b2d_rescore_fix_register_20261130", "tools.b2d_improve.b2d_s1_register_20261203",
                               "tools.b2d_improve.b2d_l1_register_20261203"], allow_failed_imports=False)
model = dict(head=dict(onedecoder_head=dict(plan_decoder=dict(type="SparsePlanDecoderFixTrace"))))
