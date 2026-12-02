#!/bin/bash
# 수정(2026-10-15): nuScenes 전체 파이프라인 — 1단계 학습 → 1단계 추론·평가 → 2단계 학습 → 2단계 추론·평가.
#   메모리 규칙: 1단계 평가는 반드시 남긴다(project_nusc_stage1_eval_then_stage2). 단계 하나라도 실패하면 멈춘다.
#   VARIANT=nodiff 를 주면 2단계만 확산 제거 비교 모델로 돈다.
#   ⚠ 실질 학습 기동은 사용자 승인 사항(CLAUDE.md).
set -e
# 수정(2026-10-16): v1 실험 config 제거(사용자 지시) — 이 v1 전체 파이프라인은 막는다. nuScenes 는 scripts/nuscenes/run_v2.sh.
echo "[run_all] v1 학습 config 는 제거됐다(configs/archive/nuscenes_v1_20261016). bash scripts/nuscenes/run_v2.sh 를 쓴다." >&2; exit 1
D=$(dirname "$0")
bash "$D/stage1_train.sh"
bash "$D/stage1_infer.sh"
bash "$D/stage2_train.sh"
bash "$D/stage2_infer.sh"
