#!/bin/bash
# 수정(2026-10-15): NAVSIM 2단계 학습 전용(1단계 latest.pth 에서 load_from). config configs/navsim/stage2/train.py → results/hipad_navsim_laq_stage2
#   사용: bash scripts/navsim/stage2_train.sh [추가 --cfg-options 인자...]
#   ⚠ 실질 epoch 학습 기동은 사용자 승인 사항(CLAUDE.md). GPU1 전용, fp32 전용.
source "$(dirname "$0")/../common.sh"
RUN=hipad_navsim_laq_stage2
[ -f results/hipad_navsim_laq_stage1/latest.pth ] || [ -f "results/$RUN/latest.pth" ] \
    || die "1단계 체크포인트(results/hipad_navsim_laq_stage1/latest.pth)가 없다 — load_from 대상."
check_gpu "${MIN_FREE_GB:-0}"
run_train configs/navsim/stage2/train.py "results/$RUN" "$@"
