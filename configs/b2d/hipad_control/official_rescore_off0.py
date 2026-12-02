# 수정(2026-11-30): 새 파일 — B2D 대조 실험 V2(docs/b2d_hipad_control_20261130.md). V1 과 같고 rescore 자차 박스 전방 오프셋만 0
#   (upstream 원본 rescore 의 'ego_box[0] += …' 는 flatten 뒤 행 색인이라 실제 오프셋이 0 이었다 — 그 동작과 같은 값).
_base_ = ["../../reference/hipad_base_b2d_stage2.py"]
model = dict(head=dict(onedecoder_head=dict(plan_decoder=dict(rescore_ego_offset=0.0))))  # 수정(2026-11-30): V2
