# 수정(2026-12-02): 통일 GRPO — NAVSIM. 공통값(./grpo_common.py) + 스트림 그룹 6(NAVSIM 2단계) + 공식 EPDMS 가중 보상 + G3 진행 항(ep) 하락 문턱.
_base_ = ["./grpo_common.py"]
grpo = dict(accum=6, g3_ep_drop=0.05, reward_weights=dict(ep=5.0, ttc=5.0, lk=2.0, hc=2.0, ec=2.0))
