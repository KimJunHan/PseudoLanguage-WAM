#!/bin/bash
# 수정(2026-10-15): Bench2Drive 2단계 학습 전용(종전 tools/run_b2d_laq_stage12.sh 의 STAGE=2 부분). 1단계 latest.pth 에서 load_from.
#   config configs/b2d/stage2/train.py → results/hipad_b2d_laq_stage2
#   사용: bash scripts/b2d/stage2_train.sh [추가 --cfg-options 인자...]
#   ⚠ 실질 epoch 학습 기동은 사용자 승인 사항(CLAUDE.md). GPU1 전용.
source "$(dirname "$0")/../common.sh"
RUN=hipad_b2d_laq_stage2
[ -f results/hipad_b2d_laq_stage1/latest.pth ] || [ -f "results/$RUN/latest.pth" ] \
    || die "1단계 체크포인트(results/hipad_b2d_laq_stage1/latest.pth)가 없다 — load_from 대상."
$PY tools/qwen_cache_b2d.py --verify --out-dir data/bench2drive_qwen_l18 || die "B2D Qwen 캐시 미완비"
check_gpu "${MIN_FREE_GB:-0}"
run_train configs/b2d/stage2/train.py "results/$RUN" "$@"
