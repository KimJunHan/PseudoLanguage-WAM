# 수정(2026-12-02): 통일 GRPO — B2D. 공통값(./grpo_common.py) + 스트림 그룹 4(B2D 2단계) + G3 진행 항(progress) 하락 문턱.
#   보상(새 충돌·새 차로 이탈 관문 × progress)은 tools/grpo_unified/b2d_reward_u.py 에 고정(설정 키 없음).
_base_ = ["./grpo_common.py"]
grpo = dict(accum=4, g3_prog_drop=0.05)
