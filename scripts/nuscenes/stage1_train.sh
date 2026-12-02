#!/bin/bash
# 수정(2026-10-15): nuScenes 1단계(det·map·track, plan/ego 손실 0) 학습 전용 스크립트.
#   종전 tools/run_nusc_laq_s1eval_s2par.sh 의 1단계 재개 루프와 같다(1-GPU, seed 0, --no-validate, latest.pth 재개).
#   config  configs/nuscenes/stage1/train.py  →  results/hipad_nusc_laq_stage1
#   사용: bash scripts/nuscenes/stage1_train.sh [추가 --cfg-options 인자...]
#   ⚠ 실질 epoch 학습 기동은 사용자 승인 사항(CLAUDE.md). GPU1 전용, fp32 전용.
source "$(dirname "$0")/../common.sh"
# 수정(2026-10-16): v1 실험 config 제거(사용자 지시) — v1 학습은 더 돌리지 않는다. nuScenes 학습은 scripts/nuscenes/run_v2.sh 를 쓴다.
die "v1 학습 config 는 제거됐다(configs/archive/nuscenes_v1_20261016). nuScenes 학습은 scripts/nuscenes/run_v2.sh 를 쓴다."
RUN=hipad_nusc_laq_stage1
check_gpu "${MIN_FREE_GB:-0}"
run_train configs/nuscenes/stage1/train.py "results/$RUN" "$@"
