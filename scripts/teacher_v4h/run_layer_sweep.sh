#!/bin/bash
# 수정(2026-12-03): v4H 학생 context 층 선택 실행기(사전 등록 docs/teacher_v4h_layer_select_prereg_20261203.md) — 새 파일, 사본으로 실행.
#  1) SFT B 끝 → fp32 병합본 B(관리기가 이미 했으면 그대로, A 학습 중이면 여기서 CPU 병합: 임시 폴더 → 원자적 이름 변경)
#  2) 층 훑기 추출 4 구간: GPU2(항상) · GPU0(teacher_mfhead_20261203 python 이 없을 때, HIPAD_ALLOW_GPU0=1). GPU1·GPU3 안 씀.
#     시작 조건 여유 ≥ 16 + 예약 34 GB(관리기 판정 경로 우선). 실패 구간은 재시도 없이 멈춤(원인 확인).
#  3) 7 층 탐침(사전 등록 설정, 동시 실행, 같은 GPU 규칙) → 4) 선택 규칙 → selected_layer.json
#  중지 = results/teacher_v4h_20261203/STOP_SWEEP
set -uo pipefail
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
NS=4; NEED_GB=16; RESERVE_GB=34; PROBE_GB=8
R=results/teacher_v4h_20261203; F=$R/full; C=$R/cache; LS=$R/layer_select; mkdir -p $LS/sh
log(){ echo "[$(date '+%m-%d %H:%M:%S')] [sweep] $*" >> $LS/run.log; }
stop(){ [ -f $R/STOP_SWEEP ] && { log "STOP_SWEEP"; exit 0; }; }
final(){ [ -f $F/sft_$1/final/adapter_config.json ]; }
w32(){ [ -f $F/merged_B_fp32/model.safetensors.index.json ] || [ -f $F/merged_B_fp32/model.safetensors ]; }
gpu_ok(){ case $1 in 2) return 0;; 0) ! pgrep -f "python .*teacher_mfhead_20261203" >/dev/null;; *) return 1;; esac; }
free_ge(){ [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $1)" -ge $(($2 * 1024)) ]; }
log "시작 pid $$"
until final B; do stop; sleep 300; done
log "SFT B final"
until w32; do
  stop
  if [ -f $F/merged_B_fp32/config.json ] || grep -q "병합 B fp32" $F/run.log 2>/dev/null; then sleep 120; continue; fi   # 관리기가 병합 중/완료
  if ! final A; then
    tmp=$F/.merged_B_fp32.tmp_cache; log "병합 B fp32(CPU) → $tmp"
    CUDA_VISIBLE_DEVICES="" python tools/vla_teacher_v3/merge_v3.py --adapter $F/sft_B/final --out $tmp --dtype fp32 >> $LS/merge_B.log 2>&1 || { log "병합 B 실패"; exit 1; }
    [ -e $F/merged_B_fp32 ] && { log "merged_B_fp32 이미 있음 — 그쪽을 쓴다"; continue; }
    mv $tmp $F/merged_B_fp32; touch $C/merged_B.byself; log "병합본 $F/merged_B_fp32"
  else sleep 120; fi
done
# 2) 추출
while true; do
  stop
  n_done=0
  for k in $(seq 0 $((NS - 1))); do [ -f $LS/sh/ex$k.done ] && n_done=$((n_done + 1)); done
  [ $n_done = $NS ] && break
  if ls $LS/sh/ex*.failed >/dev/null 2>&1 && ! ls $LS/sh/ex*.running >/dev/null 2>&1; then log "추출 실패 구간: $(ls $LS/sh/ex*.failed | xargs -n1 basename) — 원인 확인 필요"; exit 1; fi
  for g in 2 0; do
    gpu_ok $g || continue
    [ -f $LS/sh/gpu$g.pid ] && kill -0 $(cat $LS/sh/gpu$g.pid) 2>/dev/null && continue
    free_ge $g $((NEED_GB + RESERVE_GB)) || continue
    k=""; for j in $(seq 0 $((NS - 1))); do [ -f $LS/sh/ex$j.done ] || [ -f $LS/sh/ex$j.running ] || [ -f $LS/sh/ex$j.failed ] || { k=$j; break; }; done
    [ -z "$k" ] && continue
    touch $LS/sh/ex$k.running; log "추출 구간 $k/$NS GPU$g"
    ( env CUDA_VISIBLE_DEVICES=$g HIPAD_ALLOW_GPU0=$([ $g = 0 ] && echo 1 || echo 0) python tools/teacher_v4h/layer_sweep_extract.py \
        --model_fp32 $F/merged_B_fp32 --shard $k/$NS --max_vram_gb $NEED_GB >> $LS/sh/extract_$k.log 2>&1
      rc=$?; rm -f $LS/sh/ex$k.running; [ $rc = 0 ] && touch $LS/sh/ex$k.done || echo $rc > $LS/sh/ex$k.failed
      echo "[$(date '+%m-%d %H:%M:%S')] [sweep] 추출 구간 $k 끝 GPU$g rc=$rc $(grep DONE $LS/sh/extract_$k.log | tail -1)" >> $LS/run.log ) &
    echo $! > $LS/sh/gpu$g.pid; sleep 30
  done
  sleep 120
done
log "추출 끝 ($(du -sh /home1/irteam/data-vol1/src/HiP-AD/data/nuscenes/v4h_layer_sweep | cut -f1))"
# 3) 탐침 — 7 층 동시, 쓸 수 있는 GPU 에 번갈아
pids=()
for L in 8 12 16 18 20 24 28; do
  [ -f $LS/probe_L$L.json ] && continue
  while true; do
    stop; g=""
    for c in 2 0; do gpu_ok $c && free_ge $c $((PROBE_GB + RESERVE_GB)) && { g=$c; break; }; done
    [ -n "$g" ] && break; sleep 60
  done
  log "탐침 L$L GPU$g"
  env CUDA_VISIBLE_DEVICES=$g HIPAD_ALLOW_GPU0=$([ $g = 0 ] && echo 1 || echo 0) python tools/teacher_v4h/layer_sweep_probe.py --layer $L >> $LS/probe_L$L.log 2>&1 &
  pids+=($!); sleep 90
done
rcs=0; for p in "${pids[@]}"; do wait $p || rcs=1; done
[ $rcs = 0 ] || { log "탐침 실패 — 로그 확인"; exit 1; }
CUDA_VISIBLE_DEVICES="" python tools/teacher_v4h/layer_sweep_probe.py --select >> $LS/select.log 2>&1 || { log "선택 실패"; exit 1; }
SEL=$(python -c "import json;print(json.load(open('$LS/selected_layer.json'))['selected_layer'])")
log "선택 층 = $SEL ($LS/selected_layer.json)"
echo "- $(date '+%Y-%m-%d %H:%M') v4H 학생 context 층 선택(train 탐침, 사전 등록 docs/teacher_v4h_layer_select_prereg_20261203.md): L=$SEL — $LS/selected_layer.json" >> TODO.md
