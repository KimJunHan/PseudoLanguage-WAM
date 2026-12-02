#!/bin/bash
# 수정(2026-10-15): nuScenes 2단계(+motion·plan, 1단계 latest.pth 에서 load_from) 학습 전용 스크립트.
#   VARIANT=nodiff 이면 확산만 끈 비교 모델(configs/nuscenes/stage2/nodiff_train.py → results/hipad_nusc_laq_stage2_nodiff).
#   기본: configs/nuscenes/stage2/train.py → results/hipad_nusc_laq_stage2
#   사용: [VARIANT=nodiff] bash scripts/nuscenes/stage2_train.sh [추가 --cfg-options 인자...]
#   ⚠ 실질 epoch 학습 기동은 사용자 승인 사항(CLAUDE.md). GPU1 전용, fp32 전용.
source "$(dirname "$0")/../common.sh"
# 수정(2026-10-16): v1 실험 config 제거(사용자 지시) — v1 학습은 더 돌리지 않는다. nuScenes 학습은 scripts/nuscenes/run_v2.sh 를 쓴다.
die "v1 학습 config 는 제거됐다(configs/archive/nuscenes_v1_20261016). nuScenes 학습은 scripts/nuscenes/run_v2.sh 를 쓴다."
if [ "${VARIANT:-}" = "nodiff" ]; then
    RUN=hipad_nusc_laq_stage2_nodiff; CFG=configs/nuscenes/stage2/nodiff_train.py
else
    RUN=hipad_nusc_laq_stage2; CFG=configs/nuscenes/stage2/train.py
fi
[ -f results/hipad_nusc_laq_stage1/latest.pth ] || [ -f "results/$RUN/latest.pth" ] \
    || die "1단계 체크포인트(results/hipad_nusc_laq_stage1/latest.pth)가 없다 — load_from 대상."
check_gpu "${MIN_FREE_GB:-0}"
run_train "$CFG" "results/$RUN" "$@"
