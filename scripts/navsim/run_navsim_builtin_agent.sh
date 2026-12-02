#!/bin/bash
# 수정(2026-11-01): 사용자 승인 — NAVSIM devkit 채점 경로 점검용. devkit 내장 에이전트(constant_velocity_agent / human_agent)로
#   공식 1단계 러너 run_pdm_score_one_stage.py 를 navtest 전체에 돌린다(CPU 전용, ray 워커 THREADS 개, 기본 16).
#   지표 캐시는 만들지 않는다 — navsim_env.sh 의 NAVSIM_METRIC_CACHE 가 있어야 한다.
#   사용: bash scripts/navsim/run_navsim_builtin_agent.sh constant_velocity_agent [out_dir]
set -euo pipefail
AGENT=${1:?usage: run_navsim_builtin_agent.sh <constant_velocity_agent|human_agent> [out_dir]}
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/navsim_env.sh"
OUT=${2:-$NAVSIM_EXP_ROOT/sanity_${AGENT}_$(date +%Y%m%d_%H%M%S)}
THREADS=${THREADS:-16}
[ "$THREADS" -le 16 ] || { echo "THREADS=$THREADS > 16 (공용 서버 상한)"; exit 1; }
ls "$NAVSIM_METRIC_CACHE"/metadata/*.csv >/dev/null 2>&1 || { echo "[중단] 지표 캐시 없음: $NAVSIM_METRIC_CACHE"; exit 1; }
mkdir -p "$OUT"
echo "START $(date '+%F %T') agent=$AGENT threads=$THREADS out=$OUT"
"$NAVSIM_PY" "$NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_pdm_score_one_stage.py" \
  train_test_split=navtest "agent=$AGENT" "experiment_name=sanity_$AGENT" \
  "metric_cache_path=$NAVSIM_METRIC_CACHE" "output_dir=$OUT" "worker.threads_per_node=$THREADS" \
  2>&1 | tee "$OUT/navsim_eval.log"
echo "END $(date '+%F %T')"
