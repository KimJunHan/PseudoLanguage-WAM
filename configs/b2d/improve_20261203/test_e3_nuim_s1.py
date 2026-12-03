# 수정(2026-12-03): 새 파일 — B2D 개선 S1 갈래(docs/b2d_improve_prereg_20261203.md §3.1). F+L 의 fix_a(재채점 'others' 제외, 그림자 기록) 위에
#   계획 디코더만 SparsePlanDecoderS1(속도 재채점 2 Hz 3 s 지평)로 바꾼다. 나머지(모델·교사·평가 파이프라인)는 fix_a 와 같다.
_base_ = ["../agent_fix/test_e3_nuim_fix_a.py"]
custom_imports = dict(imports=["tools.b2d_teacher_register", "tools.plan_diffusion_map_register",
                               "tools.b2d_rescore_fix_register_20261130", "tools.b2d_improve.b2d_s1_register_20261203"],
                      allow_failed_imports=False)
model = dict(head=dict(onedecoder_head=dict(plan_decoder=dict(type="SparsePlanDecoderS1"))))
