#!/bin/bash
# 수정(2026-11-05): navhard_two_stage EPDMS 채점(평가 전용, CPU 워커 ≤ 8). 새 파일 — run_navsim_eval_cpu8.sh(navtest 1단계)의 2단계 판.
#   공식 2단계 러너 run_pdm_score.py + 사전 계산 궤적 에이전트(tools/navsim/navsim_laq_agent.py, pred = NavsimDataset.evaluate 의
#   navsim_pred.pkl 형식 {token: (8,3)}) + 합성 장면 경로. 지표 캐시는 절대 새로 만들지 않는다(없거나 token 이 빠지면 중단).
#   보고 값 = CSV 의 extended_pdm_score_combined 행(navhard_pred_tools.py csv 가 판독). 단순 평균은 navhard EPDMS 가 아니다.
#   사용: bash scripts/navsim/run_navhard_eval_cpu8.sh <navsim_pred.pkl> <out_dir> [navhard_infos.pkl]   (DRY=1: hydra 조립만)
set -euo pipefail
PRED=${1:?usage: run_navhard_eval_cpu8.sh <navsim_pred.pkl> <out_dir> [infos.pkl]}
OUT=${2:?out_dir}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
INFOS=${3:-$REPO/data/infos/navsim_navhard_20261105/navsim_navhard_two_stage.pkl}
source "$REPO/scripts/navsim/navsim_env.sh"
THREADS=${THREADS:-8}
[ "$THREADS" -le 8 ] || { echo "THREADS=$THREADS > 8 (상한)"; exit 1; }
CACHE=${NAVHARD_METRIC_CACHE:-$NAVSIM_EXP_ROOT/metric_cache_navhard_two_stage}
SYN=$OPENSCENE_DATA_ROOT/navhard_two_stage
TOOLS=$REPO/tools/navsim

# 지표 캐시 확인(재생성 금지): metadata csv token ⊇ navhard 1단계 450 + 2단계 5,462
ls "$CACHE"/metadata/*.csv >/dev/null 2>&1 || { echo "[중단] 지표 캐시 목록 없음: $CACHE/metadata/*.csv"; exit 1; }
"$NAVSIM_PY" -I - "$CACHE" "$INFOS" <<'EOF'
import sys, glob, os, pickle
cache, infos = sys.argv[1], sys.argv[2]
fs = sorted(glob.glob(os.path.join(cache, "metadata", "*.csv")))
paths = open(fs[0]).read().splitlines()[1:]          # devkit MetricCacheLoader 와 같이 첫 csv(헤더 1 줄)
toks = {p.split("/")[-2] for p in paths}
want = set(pickle.load(open(infos, "rb"))["metadata"]["eval_tokens"])
miss = want - toks
probe = [p for p in paths[:20] if not os.path.exists(p)]
if miss or probe:
    sys.exit(f"[중단] 캐시 누락 token {len(miss)}, 경로 없음(앞 20 중) {len(probe)} — 재생성하지 않음")
print(f"[캐시 확인] {cache}: navhard token {len(want)} 전부 있음")
EOF
"$NAVSIM_PY" -I "$TOOLS/navhard_pred_tools.py" check --pred "$PRED" --infos "$INFOS"

mkdir -p "$OUT"
ARGS=("hydra.searchpath=[pkg://navsim.planning.script.config.common,file://$TOOLS/navsim_hydra]"
      train_test_split=navhard_two_stage agent=navsim_laq_agent "agent.pred_path=$(realpath "$PRED")"
      worker=ray_distributed_no_torch "worker.threads_per_node=$THREADS"
      experiment_name=navsim_laq_navhard "metric_cache_path=$CACHE" "output_dir=$(realpath "$OUT")"
      "synthetic_sensor_path=$SYN/sensor_blobs" "synthetic_scenes_path=$SYN/synthetic_scene_pickles")
if [ "${DRY:-0}" = "1" ]; then
  PYTHONPATH="$TOOLS:${PYTHONPATH:-}" "$NAVSIM_PY" "$NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_pdm_score.py" "${ARGS[@]}" --cfg job
  exit 0
fi
PYTHONPATH="$TOOLS:${PYTHONPATH:-}" "$NAVSIM_PY" "$NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_pdm_score.py" "${ARGS[@]}" \
  2>&1 | tee "$OUT/navhard_eval.log"
CSV=$(ls -t "$OUT"/*.csv | head -1)
"$NAVSIM_PY" -I "$TOOLS/navhard_pred_tools.py" csv --csv "$CSV" --infos "$INFOS" | tee "$OUT/navhard_epdms.txt"
