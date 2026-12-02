#!/bin/bash
# 수정(2026-10-15): NAVSIM 전체 파이프라인 — 1단계 학습 → 1단계 추론 → 2단계 학습 → 2단계 추론·EPDMS(+SUBMISSION=1 이면 제출 pickle).
#   ⚠ 실질 학습 기동은 사용자 승인 사항(CLAUDE.md).
set -e
D=$(dirname "$0")
bash "$D/stage1_train.sh"
bash "$D/stage1_infer.sh"
bash "$D/stage2_train.sh"
bash "$D/stage2_infer.sh"
