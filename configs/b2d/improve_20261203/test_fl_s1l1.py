# 수정(2026-12-03): 새 파일 — T24 S1·L1 갈래(F+L 채택 시): fix_a + 디코더 S1L1(= S1 출력 + 재채점 입력 보관). L1 켬/끔은 에이전트 환경변수 L1_ENABLE.
_base_ = ["../agent_fix/test_e3_nuim_fix_a.py"]
custom_imports = dict(imports=["tools.b2d_teacher_register", "tools.plan_diffusion_map_register",
                               "tools.b2d_rescore_fix_register_20261130", "tools.b2d_improve.b2d_s1_register_20261203",
                               "tools.b2d_improve.b2d_l1_register_20261203"], allow_failed_imports=False)
model = dict(head=dict(onedecoder_head=dict(plan_decoder=dict(type="SparsePlanDecoderS1L1"))))
