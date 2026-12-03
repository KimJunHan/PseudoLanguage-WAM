#!/bin/bash
# 수정(2026-12-04): 센서 감독 교사 v4HS 캐시 묶음 검증 실행기 — 새 파일. fp32 표본 하나(기준) vs fp32 묶음(후보). bf16 금지(사용자 12-04).
#  사용: G=<gpu> MODEL=<merged_fp32> HEAD=<reghead.pt> T=<A|B> OUTD=<dir> N=56 BATCHES="4 8" CL=18 bash ...
set -uo pipefail
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
N=${N:-56}; BATCHES=${BATCHES:-"4 8"}; CL=${CL:-18}
mkdir -p $OUTD
export HIPAD_ALLOW_GPU0=$([ "$G" = 0 ] && echo 1 || echo 0)
if [ ! -f $OUTD/ref.done ]; then
  CUDA_VISIBLE_DEVICES=$G python tools/teacher_v4hs/extract_cache_v4hs_AB.py --teacher $T --model_fp32 $MODEL --head $HEAD \
    --out_root $OUTD/ref_fp32_b1_laq_cache_v4hs --max_samples $N --batch 1 --context_layer $CL --max_vram_gb 40 > $OUTD/ref_fp32_b1.log 2>&1 || { echo "ref 실패"; exit 1; }
  touch $OUTD/ref.done
fi
best=1
for b in $BATCHES; do
  CUDA_VISIBLE_DEVICES=$G python tools/teacher_v4hs/extract_cache_v4hs_AB.py --teacher $T --model_fp32 $MODEL --head $HEAD \
    --out_root $OUTD/fp32_b${b}_laq_cache_v4hs --max_samples $N --batch $b --context_layer $CL --max_vram_gb 80 > $OUTD/fp32_b$b.log 2>&1 || { echo "fp32 b$b 실패(메모리 등) — $OUTD/fp32_b$b.log"; continue; }
  CUDA_VISIBLE_DEVICES="" python tools/teacher_v4hs/verify_cache_bf16_v4hs.py --ref $OUTD/ref_fp32_b1_laq_cache_v4hs --cand $OUTD/fp32_b${b}_laq_cache_v4hs --out $OUTD/verify_fp32_b$b.json > $OUTD/verify_fp32_b$b.log 2>&1
  rc=$?; echo "fp32 b$b verify rc=$rc $(tail -1 $OUTD/verify_fp32_b$b.log | cut -c1-500)"
  [ $rc = 0 ] && best=$b
done
for f in $OUTD/ref_fp32_b1.log $OUTD/fp32_b*.log; do echo "$f: $(grep -o '\[[0-9]*/[0-9]*\] [0-9.]*s/표본' $f | tail -1)"; done
echo "BATCH=$best" > $OUTD/chosen_batch.txt; echo "선택 묶음 $best"
