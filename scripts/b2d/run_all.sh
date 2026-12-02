#!/bin/bash
# 수정(2026-10-15): Bench2Drive 전체 파이프라인 — 1단계 학습 → 1단계 개방루프 평가 → 2단계 학습 → 2단계 개방루프 평가.
#   폐쇄루프(CARLA)는 별도 승인 사항이라 포함하지 않는다(scripts/b2d/closedloop_eval.sh).
#   ⚠ 실질 학습 기동은 사용자 승인 사항(CLAUDE.md).
set -e
D=$(dirname "$0")
bash "$D/stage1_train.sh"
bash "$D/stage1_infer.sh"
bash "$D/stage2_train.sh"
bash "$D/stage2_infer.sh"
