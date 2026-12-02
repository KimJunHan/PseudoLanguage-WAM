# 수정(2026-11-26): 사용자 지시 "지도 — 언어 기반 확산 정제 관문" — 갈래 M 평가 config(./test_lang.py 와 teacher_mode 만 다름).
_base_ = ["./test_lang.py"]
model = dict(head=dict(onedecoder_head=dict(map_refiner=dict(teacher_mode="mask"))))
run_name = "hipad_nusc_mapdiff_gate_mask_test"
