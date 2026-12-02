#!/bin/bash
# 수정(2026-11-16): navsim v1.1 지표 캐시(PDMS 용) 생성. v2 캐시(metric_cache_navtest)는 MetricCache 형식이 달라 쓸 수 없다
#   (v1.1 MetricCache = file_path/trajectory/ego_state/observation/centerline/route_lane_ids/drivable_area_map).
#   공식 진입점 $NAVSIM_V1_ROOT/navsim/planning/script/run_metric_caching.py 를 그대로 부른다(코드 수정 없음).
#   - 새 폴더에만 쓴다: 캐시 폴더가 이미 있으면 멈춘다(덮어쓰기·이어쓰기 없음).
#   - CPU 전용, ray 워커 수 = THREADS(기본 16, 상한 16).
#   - 끝나면 metadata csv 가 scene_filter token 전부를 갖는지 확인(빠지면 실패 — 일부 캐시로 채점하지 않는다).
#   사용: source scripts/navsim/navsim_env.sh
#         bash tools/navsim/pdms_v1/run_metric_cache_v1.sh <split: navtest|navtest_smoke50> <새 캐시 폴더>
set -euo pipefail
SPLIT=${1:?usage: run_metric_cache_v1.sh <split> <cache_dir>}
CACHE=${2:?cache_dir}
source "$(cd "$(dirname "$0")" && pwd)/common_v1.sh"
FY=$(pdms_v1_filter_yaml "$SPLIT")
[ ! -e "$CACHE" ] || { echo "[중단] $CACHE 가 이미 있다(새 폴더에만 쓴다)"; exit 1; }
mkdir -p "$(dirname "$CACHE")"
CACHE=$(realpath -m "$CACHE")
echo "[v1.1 지표 캐시] split=$SPLIT cache=$CACHE threads=$THREADS navsim=$NAVSIM_V1_ROOT"
"$NAVSIM_PY" "$NAVSIM_V1_ROOT/navsim/planning/script/run_metric_caching.py" \
  "hydra.searchpath=[pkg://navsim.planning.script.config.common,file://$PDMS_V1_HERE/hydra]" \
  "train_test_split=$SPLIT" "cache.cache_path=$CACHE" "worker.threads_per_node=$THREADS"
pdms_v1_check_cache "$CACHE" "$FY"
