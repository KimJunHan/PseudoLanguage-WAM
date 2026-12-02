# 수정(2026-11-30): 새 파일 — B2D 대조 실험 V1(docs/b2d_hipad_control_20261130.md). 공식 HiP-AD config(reference = upstream 과 학습 배치 값만 다름)
#   + 현행 rescore 자차 박스 전방 오프셋 0.384 m(11-06 수정, configs/b2d/stage2/train.py 와 같은 값). 체크포인트 = ckpts/hipad_stage2.pth(공식).
_base_ = ["../../reference/hipad_base_b2d_stage2.py"]
model = dict(head=dict(onedecoder_head=dict(plan_decoder=dict(rescore_ego_offset=0.384))))  # 수정(2026-11-30): V1
