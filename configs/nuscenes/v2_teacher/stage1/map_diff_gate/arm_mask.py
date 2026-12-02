# 수정(2026-11-26): 사용자 지시 "지도 — 언어 기반 확산 정제 관문" — 갈래 M(같은 정제기, 교사 토큰을 0 으로 가림 = 언어 정보 0).
#   ./arm_lang.py 와 teacher_mode 하나만 다르다(구조·매개변수 수·손실·일정 같음). 디코더 본체의 언어 융합(qwen_attn)은 그대로 켜져 있다.
_base_ = ["./arm_lang.py"]
model = dict(head=dict(onedecoder_head=dict(map_refiner=dict(teacher_mode="mask"))))
run_name = "hipad_nusc_mapdiff_gate_mask"
