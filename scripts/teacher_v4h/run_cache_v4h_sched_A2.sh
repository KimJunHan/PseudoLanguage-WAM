#!/bin/bash
# 수정(2026-12-03): v4H nuScenes 캐시 선택 A(사용자 "A로 진행하자": 접두 18 층 순전파 1 번 → context + reghead) GPU 분할 스케줄러.
#  run_cache_v4h_sched_A.sh 사본(그것을 STOP_CACHE3 으로 대체) — 사용자 결정(12-03)으로 context 층 선택(layer_select/selected_layer.json) 전에는 어떤 구간도 시작하지 않고, 선택 층을 --context_layer 로 넘긴다.
#  이전 주석: 추출기 = extract_cache_v4h_A.py(fp32 병합본만 필요), 검사 = finalize_cache_v4h_A.py.
#  교사마다 배정 목록을 N(기본 8) 개 연속 구간(서로소)으로 나누고, 빈 GPU 에 한 번에 한 구간씩 띄운다(GPU 당 동시 1 작업).
#  GPU 자격: 2 = 항상, 3 = SFT A 끝난 뒤(그 전엔 A 학습을 늦추지 않게), 0 = teacher_mfhead_20261203 프로세스가 없을 때(HIPAD_ALLOW_GPU0=1). 1 = 금지.
#  구간 순서: A 가 준비되면 A 구간 먼저(임계 경로), 아니면 B. 시작 조건 = 여유 ≥ NEED + RESERVE(관리기 판정 경로 우선).
#  실패한 구간은 다시 띄우지 않는다(원인 확인 — 건너뛰기·자동 재시도 없음), 나머지는 계속. 모두 끝나면 finalize(합치기·완전성 검사).
#  중지 = results/teacher_v4h_20261203/STOP_CACHE4 (새 구간을 띄우지 않고, 도는 구간은 끝까지 둔다)
set -uo pipefail
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
N=${N:-8}; NEED_GB=${NEED_GB:-16}; RESERVE_GB=${RESERVE_GB:-34}; BATCH=${BATCH:-16}
R=results/teacher_v4h_20261203; F=$R/full; C=$R/cache; mkdir -p $C/shardsA2; SELJ=$R/layer_select/selected_layer.json
OUT=/home1/irteam/data-vol1/src/HiP-AD/data/nuscenes/laq_cache_v4h
log(){ echo "[$(date '+%m-%d %H:%M:%S')] [schedA2] $*" >> $C/run.log; }
mergedone(){ grep -q "hold-out $1 머리 추론" $F/run.log 2>/dev/null; }
mgr_merging(){ grep -q "병합 $1 bf16" $F/run.log 2>/dev/null; }
final(){ [ -f $F/sft_$1/final/adapter_config.json ]; }
weights_ok(){ for d in _fp32; do [ -f $F/merged_$1$d/model.safetensors.index.json ] || [ -f $F/merged_$1$d/model.safetensors ] || return 1; done; }
ready(){ local f=$1; final $f || return 1; mergedone $f && weights_ok $f && return 0
  # 관리기는 A 를 끝나는 즉시, B 는 두 fold 가 다 끝난 뒤 병합 → 'B 이고 A 가 아직 학습 중'일 때만 여기서 병합(임시 폴더 → 원자적 이름 변경)
  [ $f = B ] && ! final A && ! mgr_merging B || return 1
  [ -f $C/merged_B.byself ] && weights_ok B && return 0
  for d in _fp32; do   # 선택 A 는 fp32 병합본만 쓴다(bf16 은 관리기가 판정용으로 따로 병합)
    [ -f $F/merged_B$d/config.json ] && continue
    tmp=$F/.merged_B$d.tmp_cache; dt=$([ -z "$d" ] && echo bf16 || echo fp32)
    log "병합 B $dt(CPU) → $tmp"
    CUDA_VISIBLE_DEVICES="" python tools/vla_teacher_v3/merge_v3.py --adapter $F/sft_B/final --out $tmp --dtype $dt >> $C/merge_B.log 2>&1 || { log "병합 B 실패"; return 1; }
    [ -e $F/merged_B$d ] && { log "merged_B$d 이미 있음 — 관리기 병합을 기다린다"; return 1; }
    mv $tmp $F/merged_B$d; log "병합본 $F/merged_B$d"
  done
  touch $C/merged_B.byself; weights_ok B; }
gpu_ok(){ case $1 in
  2) return 0;;
  3) final A;;
  0) ! pgrep -f "python .*teacher_mfhead_20261203" >/dev/null;;
  *) return 1;; esac; }
busy(){ [ -f $C/shardsA2/gpu$1.pid ] && kill -0 $(cat $C/shardsA2/gpu$1.pid) 2>/dev/null; }
next_shard(){ local f k
  for f in A B; do ready $f || continue
    for k in $(seq 0 $((N - 1))); do
      [ -f $C/shardsA2/$f.$k.done ] || [ -f $C/shardsA2/$f.$k.running ] || [ -f $C/shardsA2/$f.$k.failed ] || { echo "$f $k"; return 0; }
    done
  done; return 1; }
launch(){ local g=$1 f=$2 k=$3
  touch $C/shardsA2/$f.$k.running
  log "구간 $f $k/$N 시작 GPU$g"
  ( env CUDA_VISIBLE_DEVICES=$g HIPAD_ALLOW_GPU0=$([ $g = 0 ] && echo 1 || echo 0) python tools/teacher_v4h/extract_cache_v4h_A.py --teacher $f \
      --model_fp32 $F/merged_${f}_fp32 --head $F/sft_$f/final/reghead.pt --out_root $OUT \
      --max_vram_gb $NEED_GB --shard $k/$N --context_layer $CL >> $C/shardsA2/extract_$f.$k.log 2>&1
    rc=$?; rm -f $C/shardsA2/$f.$k.running
    if [ $rc = 0 ]; then touch $C/shardsA2/$f.$k.done; else echo $rc > $C/shardsA2/$f.$k.failed; fi
    echo "[$(date '+%m-%d %H:%M:%S')] [schedA2] 구간 $f $k/$N 끝 GPU$g rc=$rc $(grep DONE $C/shardsA2/extract_$f.$k.log | tail -1 | cut -c1-160)" >> $C/run.log ) &
  echo $! > $C/shardsA2/gpu$g.pid; }
alldone(){ local f k; for f in A B; do for k in $(seq 0 $((N - 1))); do [ -f $C/shardsA2/$f.$k.done ] || return 1; done; done; }
anyrun(){ ls $C/shardsA2/*.running >/dev/null 2>&1; }

log "스케줄러 시작 pid $$ (N=$N, 필요 ${NEED_GB} + 예약 ${RESERVE_GB} GB, 선택 A, GPU 2·3(A 끝 뒤)·0(mfhead 없을 때))"
until [ -f $SELJ ]; do [ -f $R/STOP_CACHE4 ] && { log "STOP_CACHE4 — 층 선택 전 종료"; exit 0; }; sleep 300; done
CL=$(python -c "import json;print(int(json.load(open('$SELJ'))['selected_layer']))")
log "context 층 = $CL (선택 파일 $SELJ) — 구간 시작 허용"
while true; do
  if alldone; then break; fi
  if [ -f $R/STOP_CACHE4 ]; then anyrun || { log "STOP_CACHE4 — 도는 구간 없음, 종료"; exit 0; }; sleep 120; continue; fi
  for g in 2 3 0; do
    gpu_ok $g || continue
    busy $g && continue
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $g)
    [ "$free" -ge $(((NEED_GB + RESERVE_GB) * 1024)) ] || continue
    s=$(next_shard) || continue
    launch $g $s
    sleep 30
  done
  if ls $C/shardsA2/*.failed >/dev/null 2>&1 && ! anyrun && ! next_shard >/dev/null; then log "실패 구간 있음: $(ls $C/shardsA2/*.failed | xargs -n1 basename) — 원인 확인 필요, 종료"; exit 1; fi
  sleep 120
done
log "모든 구간 끝 → finalize"
CUDA_VISIBLE_DEVICES="" python tools/teacher_v4h/finalize_cache_v4h_A.py --root $OUT --shards $N >> $C/finalizeA.log 2>&1; rc=$?
log "finalize rc=$rc $(tail -1 $C/finalizeA.log | cut -c1-200)"
[ $rc = 0 ] && echo "- $(date '+%Y-%m-%d %H:%M') v4H nuScenes 캐시(선택 A) 완료(34,149 × context L$CL·reghead L18, $OUT, 분할 $N×2) — v4H 판정 불통과면 폐기 대상" >> TODO.md
exit $rc
