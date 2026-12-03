#!/bin/bash
# 수정(2026-12-03): v4H nuScenes 캐시 대기 실행기 — 새 파일(사본으로 실행). 사용자 "2번3번만 진행하자"(12-03 21시대):
#   판정 전에 fold 교사 SFT 가 끝나는 대로 캐시를 만든다(v4H 불통과면 폐기 — 사용자 수용). 관리기(pid 3619913)는 건드리지 않는다.
#  인자: FOLD(A|B) GPU(A→3, B→2). GPU0·GPU1 금지.
#  병합본: 관리기가 이미 만들었으면(로그 'hold-out <f> 머리 추론') 그것을 쓰고, 아니면 이 실행기가 임시 폴더에 병합 → 원자적 이름 변경
#   (관리기는 config.json 이 있으면 병합을 건너뛰므로 같은 결과를 재사용한다; 관리기 B 병합은 A 가 끝나야 시작되므로 B 는 여기서 먼저 만든다).
#  메모리: 캐시 필요 NEED_GB + 관리기 판정 경로 몫 RESERVE_GB 가 비어 있을 때만 시작(판정 경로 우선). 중지 = results/teacher_v4h_20261203/STOP_CACHE
set -uo pipefail
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
f=${FOLD:?FOLD}; g=${GPU:?GPU}
[ "$g" = 0 ] || [ "$g" = 1 ] && { echo "GPU$g 금지"; exit 1; }
NEED_GB=${NEED_GB:-40}; RESERVE_GB=${RESERVE_GB:-34}; BATCH=${BATCH:-8}
R=results/teacher_v4h_20261203; F=$R/full; C=$R/cache; mkdir -p $C
OUT=/home1/irteam/data-vol1/src/HiP-AD/data/nuscenes/laq_cache_v4h
log(){ echo "[$(date '+%m-%d %H:%M:%S')] [$f] $*" >> $C/run.log; }
log "대기 실행기 시작 pid $$ GPU$g (필요 ${NEED_GB} + 예약 ${RESERVE_GB} GB)"
until [ -f $F/sft_$f/final/adapter_config.json ]; do [ -f $R/STOP_CACHE ] && { log STOP; exit 0; }; sleep 120; done
log "SFT $f final 확인"
mergedone(){ grep -q "hold-out $f 머리 추론" $F/run.log 2>/dev/null; }
mgr_merging(){ grep -q "병합 $f bf16" $F/run.log 2>/dev/null; }
other=$([ $f = A ] && echo B || echo A)
# 관리기는 A 를 끝나는 즉시 병합하고, B 는 두 fold 가 다 끝난 뒤 병합한다 → 직접 병합은 'B 이고 A 가 아직 학습 중'일 때만
if ! mergedone; then
  if [ $f = A ] || [ -f $F/sft_$other/final/adapter_config.json ] || mgr_merging; then
    log "관리기가 병합 중 — 끝날 때까지 대기"; until mergedone; do sleep 60; done
  else
    for d in "" _fp32; do
      [ -f $F/merged_${f}${d}/config.json ] && continue
      tmp=$F/.merged_${f}${d}.tmp_cache; dt=$([ -z "$d" ] && echo bf16 || echo fp32)
      log "병합 $f $dt(CPU) → $tmp"
      CUDA_VISIBLE_DEVICES="" python tools/vla_teacher_v3/merge_v3.py --adapter $F/sft_$f/final --out $tmp --dtype $dt >> $C/merge_$f.log 2>&1 || { log "병합 실패"; exit 1; }
      if [ -e $F/merged_${f}${d} ]; then log "관리기가 같은 병합본을 만들었다 — 관리기 병합 끝까지 대기 후 그것을 쓴다($tmp 는 보존)"; until mergedone; do sleep 60; done; else mv $tmp $F/merged_${f}${d}; log "병합본 $F/merged_${f}${d}"; fi
    done
  fi
fi
for d in "" _fp32; do [ -f $F/merged_${f}${d}/model.safetensors.index.json ] || [ -f $F/merged_${f}${d}/model.safetensors ] || { log "병합본 가중치 없음 merged_${f}${d}"; exit 1; }; done
while true; do
  [ -f $R/STOP_CACHE ] && { log STOP; exit 0; }
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $g)
  [ "$free" -ge $(((NEED_GB + RESERVE_GB) * 1024)) ] && break
  sleep 120
done
log "캐시 추출 시작 GPU$g (여유 $((free / 1024)) GB) → $OUT"
CUDA_VISIBLE_DEVICES=$g python tools/teacher_v4h/extract_cache_v4h.py --teacher $f --model_bf16 $F/merged_$f --model_fp32 $F/merged_${f}_fp32 \
  --head $F/sft_$f/final/reghead.pt --out_root $OUT --batch $BATCH --max_vram_gb $NEED_GB >> $C/extract_$f.log 2>&1
rc=$?; log "캐시 추출 끝 rc=$rc $(grep DONE $C/extract_$f.log | tail -1 | cut -c1-300)"
[ $rc = 0 ] && echo "- $(date '+%Y-%m-%d %H:%M') v4H nuScenes 캐시 교사 $f 끝($OUT, $(grep DONE $C/extract_$f.log | tail -1 | cut -c1-120)) — v4H 판정 불통과면 폐기 대상" >> TODO.md
exit $rc
