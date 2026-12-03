#!/bin/bash
# 수정(2026-12-03): 교사 v4 파일럿(fold A, train 부분집합 3,265, 1 에폭) → 병합 → E1000 생성 → 사전 등록 판정(§3.1). 사본으로 실행.
# GPU: 인자 GPUS(기본 "3 2") 중 여유 ≥ NEED_GB 인 첫 GPU. GPU0·GPU1 금지. 중지 = results/teacher_v4_20261203/STOP
set -uo pipefail
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
R=results/teacher_v4_20261203; P=$R/pilot_A; mkdir -p $P
GPUS=${GPUS:-"3 2"}
log(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $P/run.log; }
pick(){ local need=$1; while true; do
  [ -f $R/STOP ] && { log STOP; exit 0; }
  for g in $GPUS; do
    [ "$g" = 0 ] || [ "$g" = 1 ] && continue
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $g)
    if [ "$free" -ge $((need*1024)) ]; then echo $g; return; fi
  done; sleep 120; done; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True V4_TRAIN_SUBSET=$R/pilot_train_tokens.json
if [ ! -f $P/train/final/adapter_config.json ] && [ ! -f $P/train/DONE ]; then
  g=$(pick 42); log "SFT 시작 GPU$g (여유 ≥ 42 GB)"
  CUDA_VISIBLE_DEVICES=$g python tools/teacher_v4/sft_v4.py --fold A --data_dir data/vla_teacher/v4 \
    --base results/vla_teacher/merged_foldA_qa --max_answer_tokens 1400 --batch 1 --accum 16 --epochs 1 \
    --system data --prev on --max_vram_gb 38 --holdout_every 100000 --save_every 50 --workers 6 --seed 0 \
    --out $P/train $([ -f $P/train/latest/trainer_state.pt ] && echo --resume) >> $P/train.log 2>&1 || { log "SFT 실패 rc=$?"; exit 1; }
  touch $P/train/DONE; log "SFT 끝"
fi
AD=$(ls -d $P/train/final 2>/dev/null || ls -d $P/train/best 2>/dev/null)
if [ ! -f $P/merged/config.json ]; then
  log "병합(CPU) $AD"; CUDA_VISIBLE_DEVICES="" python tools/vla_teacher_v3/merge_v3.py --adapter $AD --out $P/merged >> $P/merge.log 2>&1 || { log "병합 실패"; exit 1; }
fi
if ! grep -q "생성 끝" $P/gen.log 2>/dev/null; then
  g=$(pick 32); log "E1000 생성 GPU$g"
  CUDA_VISIBLE_DEVICES=$g python tools/teacher_v4/gen_v4.py --model $P/merged --tokens $R/E1000_tokens.json --split train \
    --out $P/gen_E1000.jsonl --batch 8 --max_vram_gb 30 >> $P/gen.log 2>&1 || { log "생성 실패"; exit 1; }
fi
log "판정(CPU)"; CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 python tools/teacher_v4/score_v4.py --gen $P/gen_E1000.jsonl --split train --tag pilotA_E1000 >> $P/judge.log 2>&1
log "판정 끝 $(tail -1 $P/judge.log | cut -c1-400)"
echo "- $(date '+%Y-%m-%d %H:%M') 교사 v4 파일럿 판정 끝: $(tail -1 $P/judge.log | cut -c1-300) (results/teacher_v4_20261203/judge_pilotA_E1000.json)" >> TODO.md
