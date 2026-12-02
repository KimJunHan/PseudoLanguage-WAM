#!/bin/bash
# 수정(2026-11-16): navsim v1.1 PDMS 채점(navtest). 공식 진입점 $NAVSIM_V1_ROOT/navsim/planning/script/run_pdm_score.py 를
#   그대로 부르고, 에이전트만 사전 계산 궤적 재생(navsim_laq_agent_v1, v2 EPDMS 경로와 같은 궤적 변환)으로 준다.
#   - 출력 폴더는 새 폴더여야 한다(있으면 멈춤 — 기존 결과 보존).
#   - 채점 전에 지표 캐시가 scene_filter token 을 모두 갖는지 확인(재생성하지 않음).
#   - 끝나면 check_pdms_v1_csv.py 로 전 장면 valid 를 강제하고 그때만 PDMS 를 pdms_v1.json 에 쓴다.
#   사용: source scripts/navsim/navsim_env.sh
#         bash tools/navsim/pdms_v1/run_pdms_v1.sh <navsim_pred.pkl> <새 출력 폴더> [split=navtest] [cache=$NAVSIM_EXP_ROOT/metric_cache_navtest_v1_1] [infos.pkl]
set -euo pipefail
PRED=${1:?usage: run_pdms_v1.sh <navsim_pred.pkl> <out_dir> [split] [cache] [infos]}
OUT=${2:?out_dir}
SPLIT=${3:-navtest}
source "$(cd "$(dirname "$0")" && pwd)/common_v1.sh"
CACHE=${4:-$NAVSIM_EXP_ROOT/metric_cache_navtest_v1_1}
INFOS=${5:-}
FY=$(pdms_v1_filter_yaml "$SPLIT")
[ -f "$PRED" ] || { echo "[중단] 예측 없음: $PRED"; exit 1; }
[ ! -e "$OUT" ] || { echo "[중단] $OUT 가 이미 있다(새 폴더에만 쓴다)"; exit 1; }
pdms_v1_check_cache "$CACHE" "$FY"
mkdir -p "$OUT"
OUT=$(realpath "$OUT")
PRED=$(realpath "$PRED")
sha256sum "$PRED" > "$OUT/pred.sha256"
echo "[v1.1 PDMS] pred=$PRED split=$SPLIT cache=$CACHE out=$OUT threads=$THREADS"
"$NAVSIM_PY" "$NAVSIM_V1_ROOT/navsim/planning/script/run_pdm_score.py" \
  "hydra.searchpath=[pkg://navsim.planning.script.config.common,file://$PDMS_V1_HERE/hydra]" \
  "train_test_split=$SPLIT" agent=navsim_laq_agent_v1 "agent.pred_path=$PRED" \
  experiment_name=navsim_laq_pdms_v1 "metric_cache_path=$CACHE" "output_dir=$OUT" \
  "worker.threads_per_node=$THREADS" 2>&1 | tee "$OUT/pdms_v1_eval.log"
CSV=$(ls -t "$OUT"/*.csv | head -1)
"$NAVSIM_PY" -I "$PDMS_V1_HERE/check_pdms_v1_csv.py" --csv "$CSV" --scene-filter "$FY" \
  ${INFOS:+--infos "$INFOS"} --json-out "$OUT/pdms_v1.json" | tee "$OUT/pdms_v1_check.log"
