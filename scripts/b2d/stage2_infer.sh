#!/bin/bash
# 수정(2026-10-15): Bench2Drive 2단계 개방루프 추론+평가(det·map·motion·계획 L2/충돌). 종전 tools/eval_b2d_laq_openloop.sh 2 와 같다.
#   결과 evaluation/hipad_b2d_laq_stage2_openloop/ . 폐쇄루프(Driving Score)는 scripts/b2d/closedloop_eval.sh.
#   사용: bash scripts/b2d/stage2_infer.sh [ckpt (기본 results/hipad_b2d_laq_stage2/latest.pth)] [추가 cfg-options ...]
source "$(dirname "$0")/../common.sh"
RUN=hipad_b2d_laq_stage2
CKPT=${1:-results/$RUN/latest.pth}; shift $(( $# > 0 ? 1 : 0 ))
check_gpu "${MIN_FREE_GB:-0}"
run_eval configs/b2d/stage2/test.py "$CKPT" "evaluation/${RUN}_openloop" "$@"
