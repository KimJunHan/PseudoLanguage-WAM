#!/bin/bash
# 수정(2026-12-04): 센서 감독 교사 v4HS nuScenes 학생 캐시(선택 A: context 선택 층 + reghead 18 층) 스케줄러 — run_cache_v4h_sched_A2.sh 사본(사본으로 실행).
#  바뀐 점: 추출기 extract_cache_v4hs_AB.py(fp32·SDPA math·TF32 없음, 같은 길이 묶음 — 묶음 크기 = 층 훑기 실행기의 검증 결과 chosen_batch.txt, bf16 금지),
#   출력 data/nuscenes/laq_cache_v4hs, 사용자 12-04 ③ 투기적 겹치기: 판정 전에 시작(fold 마다 fp32 병합이 끝나고 층이 선택되면), 불통과면 산출은 '미사용' 표시만(삭제 없음).
#   GPU = v4HS SFT 가 돌지 않는 GPU(2·3) + GPU0(HIPAD_ALLOW_GPU0=1, 여유 있을 때). GPU1 금지. 시작 조건 여유 ≥ NEED + 예약 34 GB(판정 경로 우선).
#  교사마다 배정 목록을 N(기본 8) 연속 구간(서로소). 실패 구간 재시도 없음(원인 확인). 모두 끝나면 finalize_cache_v4hs_A.py.
#  중지 = results/teacher_v4hs_20261203/STOP_CACHE (새 구간을 띄우지 않고, 도는 구간은 끝까지 둔다)
set -uo pipefail
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
N=${N:-8}; NEED_GB=${NEED_GB:-64}; RESERVE_GB=${RESERVE_GB:-34}
R=results/teacher_v4hs_20261203; F=$R/full; C=$R/cache; mkdir -p $C/shards; SELJ=$R/layer_select/selected_layer.json
OUT=/home1/irteam/data-vol1/src/HiP-AD/data/nuscenes/laq_cache_v4hs
log(){ echo "[$(date '+%m-%d %H:%M:%S')] [sched-v4HS] $*" >> $C/run.log; }
sft_running(){ [ -f $F/sft_$1.pid ] && kill -0 $(cat $F/sft_$1.pid) 2>/dev/null; }
ready(){ [ -f $F/merged_$1_fp32.ready ] && [ -f $F/sft_$1/final/reghead.pt ]; }
gpu_ok(){ case $1 in 3) ! sft_running A;; 2) ! sft_running B;; 0) return 0;; *) return 1;; esac; }
busy(){ [ -f $C/shards/gpu$1.pid ] && kill -0 $(cat $C/shards/gpu$1.pid) 2>/dev/null; }
sweep_busy(){ [ -f $R/layer_select/sh/gpu$1.pid ] && kill -0 $(cat $R/layer_select/sh/gpu$1.pid) 2>/dev/null; }
next_shard(){ local f k
  for f in $(cat $R/layer_select/teacher.txt 2>/dev/null) A B; do ready $f || continue
    for k in $(seq 0 $((N - 1))); do
      [ -f $C/shards/$f.$k.done ] || [ -f $C/shards/$f.$k.running ] || [ -f $C/shards/$f.$k.failed ] || { echo "$f $k"; return 0; }
    done
  done; return 1; }
launch(){ local g=$1 f=$2 k=$3
  touch $C/shards/$f.$k.running
  log "구간 $f $k/$N 시작 GPU$g (context L$CL, 묶음 $B)"
  ( env CUDA_VISIBLE_DEVICES=$g HIPAD_ALLOW_GPU0=$([ $g = 0 ] && echo 1 || echo 0) python tools/teacher_v4hs/extract_cache_v4hs_AB.py --teacher $f \
      --model_fp32 $F/merged_${f}_fp32 --head $F/sft_$f/final/reghead.pt --out_root $OUT \
      --max_vram_gb $NEED_GB --shard $k/$N --context_layer $CL --batch $B >> $C/shards/extract_$f.$k.log 2>&1
    rc=$?; rm -f $C/shards/$f.$k.running
    if [ $rc = 0 ]; then touch $C/shards/$f.$k.done; else echo $rc > $C/shards/$f.$k.failed; fi
    echo "[$(date '+%m-%d %H:%M:%S')] [sched-v4HS] 구간 $f $k/$N 끝 GPU$g rc=$rc $(grep DONE $C/shards/extract_$f.$k.log | tail -1 | cut -c1-160)" >> $C/run.log ) &
  echo $! > $C/shards/gpu$g.pid; }
alldone(){ local f k; for f in A B; do for k in $(seq 0 $((N - 1))); do [ -f $C/shards/$f.$k.done ] || return 1; done; done; }
anyrun(){ ls $C/shards/*.running >/dev/null 2>&1; }

log "스케줄러 시작 pid $$ (N=$N, 필요 ${NEED_GB} + 예약 ${RESERVE_GB} GB, 출력 $OUT)"
until [ -f $SELJ ]; do [ -f $R/STOP_CACHE ] && { log "STOP_CACHE — 층 선택 전 종료"; exit 0; }; sleep 300; done
CL=$(python -c "import json;print(int(json.load(open('$SELJ'))['selected_layer']))")
T0=$(cat $R/layer_select/teacher.txt)
B=$(grep -o '[0-9]*' $R/verify_batch_$T0/chosen_batch.txt 2>/dev/null || echo 1)
log "context 층 = $CL, 묶음 = $B (검증 $R/verify_batch_$T0) — 구간 시작 허용"
while true; do
  if alldone; then break; fi
  if [ -f $R/STOP_CACHE ]; then anyrun || { log "STOP_CACHE — 도는 구간 없음, 종료"; exit 0; }; sleep 120; continue; fi
  for g in 3 2 0; do
    gpu_ok $g || continue
    busy $g && continue
    sweep_busy $g && continue
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $g)
    [ "$free" -ge $(((NEED_GB + RESERVE_GB) * 1024)) ] || continue
    s=$(next_shard) || continue
    launch $g $s
    sleep 30
  done
  if ls $C/shards/*.failed >/dev/null 2>&1 && ! anyrun && ! next_shard >/dev/null; then log "실패 구간 있음: $(ls $C/shards/*.failed | xargs -n1 basename) — 원인 확인 필요, 종료"; exit 1; fi
  sleep 120
done
log "모든 구간 끝 → finalize"
CUDA_VISIBLE_DEVICES="" python tools/teacher_v4hs/finalize_cache_v4hs_A.py --root $OUT --shards $N >> $C/finalize.log 2>&1; rc=$?
log "finalize rc=$rc $(tail -1 $C/finalize.log | cut -c1-200)"
[ $rc = 0 ] && echo "- $(date '+%Y-%m-%d %H:%M') v4HS nuScenes 캐시(선택 A, fp32 묶음 $B) 완료(34,149 × context L$CL·reghead L18, $OUT, 분할 $N×2) — v4HS 판정 불통과면 미사용 표시" >> TODO.md
exit $rc
