#!/bin/bash
# 수정(2026-10-15): NAVSIM 1단계 추론(navtest). NavsimDataset.evaluate 가 계획 궤적을 evaluation/hipad_navsim_laq_stage1/navsim_pred.pkl 로 저장한다.
#   1단계는 계획 손실이 꺼져 있어 EPDMS 채점은 2단계(scripts/navsim/stage2_infer.sh)에서만 한다.
#   사용: bash scripts/navsim/stage1_infer.sh [ckpt (기본 results/hipad_navsim_laq_stage1/latest.pth)] [추가 cfg-options ...]
source "$(dirname "$0")/../common.sh"
RUN=hipad_navsim_laq_stage1
CKPT=${1:-results/$RUN/latest.pth}; shift $(( $# > 0 ? 1 : 0 ))
check_gpu "${MIN_FREE_GB:-0}"
run_eval configs/navsim/stage1/test.py "$CKPT" "evaluation/$RUN" "$@"
