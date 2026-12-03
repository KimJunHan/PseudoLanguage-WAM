#!/bin/bash
# 수정(2026-12-04): 센서 감독 교사 v4HS 학생 context 층 선택 실행기 — scripts/teacher_v4h/run_layer_sweep.sh 사본(사본으로 실행).
#  사전 등록: docs/teacher_v4h_layer_select_prereg_20261203.md 규칙을 v4HS 에 다시 등록(docs/teacher_v4hs_prereg_20261203.md §8 덧붙임).
#  바뀐 점(사용자 12-04 ①③): 먼저 fp32 병합이 끝난 fold 교사 X 로(자료 = train.(X 아닌 쪽)), 판정 전에 투기적으로 시작.
#   fp32 만(bf16 금지), 같은 길이 묶음 순전파(묶음 = 검증 통과한 크기, 실패면 1). 검증 = verify_cache_bf16_v4hs.sh(context 층 28 = 가장 깊은 후보).
#   GPU = v4HS SFT 가 돌지 않는 GPU(2·3) + GPU0(여유 있을 때, HIPAD_ALLOW_GPU0=1). GPU1 금지. 시작 조건 여유 ≥ 필요 + 예약 34 GB(판정 경로 우선).
#  중지 = results/teacher_v4hs_20261203/STOP_SWEEP
set -uo pipefail
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
NS=4; NEED_GB=${NEED_GB:-72}; RESERVE_GB=34; PROBE_GB=8
R=results/teacher_v4hs_20261203; F=$R/full; LS=$R/layer_select; mkdir -p $LS/sh
SW=/home1/irteam/data-vol1/src/HiP-AD/data/nuscenes/v4hs_layer_sweep
log(){ echo "[$(date '+%m-%d %H:%M:%S')] [sweep-v4HS] $*" >> $LS/run.log; }
stop(){ [ -f $R/STOP_SWEEP ] && { log "STOP_SWEEP"; exit 0; }; }
sft_running(){ [ -f $F/sft_$1.pid ] && kill -0 $(cat $F/sft_$1.pid) 2>/dev/null; }
gpu_ok(){ case $1 in 3) ! sft_running A;; 2) ! sft_running B;; 0) return 0;; *) return 1;; esac; }
free_ge(){ [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $1)" -ge $(($2 * 1024)) ]; }
pickg(){ local need=$1 g; for g in 3 2 0; do gpu_ok $g && free_ge $g $need && { echo $g; return 0; }; done; return 1; }
log "시작 pid $$"
T=""
until [ -n "$T" ]; do stop
  for f in A B; do [ -f $F/merged_${f}_fp32.ready ] && { T=$f; break; }; done
  [ -n "$T" ] || sleep 300
done
log "교사 $T fp32 병합본 준비 — 층 훑기 교사 = $T (자료 train.$([ $T = A ] && echo B || echo A))"
echo "$T" > $LS/teacher.txt
# 1) 묶음 검증(fp32 묶음 vs 표본 하나)
VD=$R/verify_batch_$T
if [ ! -f $VD/chosen_batch.txt ]; then
  until g=$(pickg $((NEED_GB + RESERVE_GB))); do stop; sleep 120; done
  log "묶음 검증 GPU$g → $VD"
  G=$g MODEL=$F/merged_${T}_fp32 HEAD=$F/sft_$T/final/reghead.pt T=$T OUTD=$VD N=56 BATCHES="4 8" CL=28 bash scripts/teacher_v4hs/verify_cache_bf16_v4hs.sh >> $LS/verify.log 2>&1
fi
B=$(grep -o '[0-9]*' $VD/chosen_batch.txt 2>/dev/null || echo 1)
log "묶음 = $B ($(tail -3 $LS/verify.log | tr '\n' ' ' | cut -c1-300))"
# 2) 추출
while true; do
  stop
  n_done=0
  for k in $(seq 0 $((NS - 1))); do [ -f $LS/sh/ex$k.done ] && n_done=$((n_done + 1)); done
  [ $n_done = $NS ] && break
  if ls $LS/sh/ex*.failed >/dev/null 2>&1 && ! ls $LS/sh/ex*.running >/dev/null 2>&1; then log "추출 실패 구간: $(ls $LS/sh/ex*.failed | xargs -n1 basename) — 원인 확인 필요"; exit 1; fi
  for g in 3 2 0; do
    gpu_ok $g || continue
    [ -f $LS/sh/gpu$g.pid ] && kill -0 $(cat $LS/sh/gpu$g.pid) 2>/dev/null && continue
    free_ge $g $((NEED_GB + RESERVE_GB)) || continue
    k=""; for j in $(seq 0 $((NS - 1))); do [ -f $LS/sh/ex$j.done ] || [ -f $LS/sh/ex$j.running ] || [ -f $LS/sh/ex$j.failed ] || { k=$j; break; }; done
    [ -z "$k" ] && continue
    touch $LS/sh/ex$k.running; log "추출 구간 $k/$NS GPU$g 묶음 $B"
    ( env CUDA_VISIBLE_DEVICES=$g HIPAD_ALLOW_GPU0=$([ $g = 0 ] && echo 1 || echo 0) python tools/teacher_v4hs/layer_sweep_extract_v4hs.py \
        --teacher $T --model_fp32 $F/merged_${T}_fp32 --shard $k/$NS --batch $B --max_vram_gb $NEED_GB --out $SW >> $LS/sh/extract_$k.log 2>&1
      rc=$?; rm -f $LS/sh/ex$k.running; [ $rc = 0 ] && touch $LS/sh/ex$k.done || echo $rc > $LS/sh/ex$k.failed
      echo "[$(date '+%m-%d %H:%M:%S')] [sweep-v4HS] 추출 구간 $k 끝 GPU$g rc=$rc $(grep DONE $LS/sh/extract_$k.log | tail -1)" >> $LS/run.log ) &
    echo $! > $LS/sh/gpu$g.pid; sleep 30
  done
  sleep 120
done
log "추출 끝 ($(du -sh $SW | cut -f1))"
# 3) 탐침 — 7 층(사전 등록 설정 그대로)
pids=()
for L in 8 12 16 18 20 24 28; do
  [ -f $LS/probe_L$L.json ] && continue
  while true; do stop; g=$(pickg $((PROBE_GB + RESERVE_GB))) && break; sleep 60; done
  log "탐침 L$L GPU$g"
  env CUDA_VISIBLE_DEVICES=$g HIPAD_ALLOW_GPU0=$([ $g = 0 ] && echo 1 || echo 0) python tools/teacher_v4h/layer_sweep_probe.py --layer $L --root $SW --out $LS >> $LS/probe_L$L.log 2>&1 &
  pids+=($!); sleep 90
done
rcs=0; for p in "${pids[@]}"; do wait $p || rcs=1; done
[ $rcs = 0 ] || { log "탐침 실패 — 로그 확인"; exit 1; }
CUDA_VISIBLE_DEVICES="" python tools/teacher_v4h/layer_sweep_probe.py --select --out $LS >> $LS/select.log 2>&1 || { log "선택 실패"; exit 1; }
SEL=$(python -c "import json;print(json.load(open('$LS/selected_layer.json'))['selected_layer'])")
log "선택 층 = $SEL ($LS/selected_layer.json)"
echo "- $(date '+%Y-%m-%d %H:%M') v4HS 학생 context 층 선택(train 탐침, 교사 $T, 판정 전 투기적 — 불통과면 미사용): L=$SEL — $LS/selected_layer.json" >> TODO.md
