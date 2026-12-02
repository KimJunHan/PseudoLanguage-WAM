# 수정(2026-12-01): 사용자 결정 "지도 개선 관문" — 새 평가 config. 갈래 B = ../../v2_teacher/stage1/test_e3_nuim_ddp4.py 그대로(+ 같은 custom_imports).
_base_ = ["../../v2_teacher/stage1/test_e3_nuim_ddp4.py"]
custom_imports = dict(imports=["tools.map_gap_register"], allow_failed_imports=False)
run_name = "map_gap_gate_s1_B"
