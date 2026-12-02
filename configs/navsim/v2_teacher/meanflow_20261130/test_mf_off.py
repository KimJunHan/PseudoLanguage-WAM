# 신규(2026-11-30): MeanFlow 꺼짐 검사용 — test_mf.py 와 같되 replace_output=False(머리는 계산만, 출력 불변).
#   관문 0 단계: 같은 GRPO s0 가중치로 원래 평가 config 덤프와 modes16·raw16·resc16·feat16 이 비트 동일해야 한다.
_base_ = ["./test_mf.py"]
model = dict(head=dict(onedecoder_head=dict(plan_meanflow=dict(replace_output=False))))
