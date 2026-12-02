#!/bin/bash
# 수정(2026-10-15): NAVSIM 1단계 학습 전용(navtrain, 처음부터). config configs/navsim/stage1/train.py → results/hipad_navsim_laq_stage1
#   전제: data/kmeans/navsim_*.npy 앵커와 NAVSIM Qwen 캐시(tools/qwen_cache_navsim.py)가 준비돼 있어야 한다(없으면 즉시 실패).
#   사용: bash scripts/navsim/stage1_train.sh [추가 --cfg-options 인자...]
#   ⚠ 실질 epoch 학습 기동은 사용자 승인 사항(CLAUDE.md). GPU1 전용, fp32 전용.
source "$(dirname "$0")/../common.sh"
RUN=hipad_navsim_laq_stage1
check_gpu "${MIN_FREE_GB:-0}"
run_train configs/navsim/stage1/train.py "results/$RUN" "$@"
