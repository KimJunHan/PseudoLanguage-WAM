#!/bin/bash
# 수정(2026-10-15): Bench2Drive 1단계 학습 전용(종전 tools/run_b2d_laq_stage12.sh 의 stage1 부분).
#   기동 전 Qwen 캐시 완비 확인(GPU 불필요) — 누락 표본이 있으면 학습을 시작하지 않는다.
#   config configs/b2d/stage1/train.py → results/hipad_b2d_laq_stage1 (full B2D, worker 6 = B2D RAM 상한, fp32)
#   사용: bash scripts/b2d/stage1_train.sh [추가 --cfg-options 인자...]
#   ⚠ 실질 epoch 학습 기동은 사용자 승인 사항(CLAUDE.md). GPU1 전용.
source "$(dirname "$0")/../common.sh"
RUN=hipad_b2d_laq_stage1
$PY tools/qwen_cache_b2d.py --verify --out-dir data/bench2drive_qwen_l18 || die "B2D Qwen 캐시 미완비"
check_gpu "${MIN_FREE_GB:-0}"
run_train configs/b2d/stage1/train.py "results/$RUN" "$@"
