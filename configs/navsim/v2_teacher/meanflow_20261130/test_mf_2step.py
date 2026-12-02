# 신규(2026-11-30): MeanFlow 2 스텝 추론(진단 전용, 관문 판정에 쓰지 않음) — test_mf.py 와 같되 infer_steps=2.
_base_ = ["./test_mf.py"]
model = dict(head=dict(onedecoder_head=dict(plan_meanflow=dict(infer_steps=2))))
