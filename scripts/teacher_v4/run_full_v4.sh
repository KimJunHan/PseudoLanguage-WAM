#!/bin/bash
# 수정(2026-12-03): 교사 v4 본 학습(사전 등록 §3.2) — 파일럿 PASS 일 때만 진행. fold A·B SFT(병행) → 병합 → val 생성(A→val.B, B→val.A) → val 1 회 판정.
# 사본으로 실행. GPU: GPUS(기본 "3 2") 중 여유 ≥ NEED 인 GPU, GPU0 은 HIPAD_ALLOW_GPU0=1 일 때만, GPU1 금지. 중지 = results/teacher_v4_20261203/STOP
set -uo pipefail
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
R=results/teacher_v4_20261203; F=$R/full; mkdir -p $F
GPUS=${GPUS:-"3 2"}
log(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $F/run.log; }
pick(){ local need=$1; while true; do
  [ -f $R/STOP ] && { log STOP; exit 0; }
  for g in $GPUS; do
    [ "$g" = 1 ] && continue
    [ "$g" = 0 ] && [ "${HIPAD_ALLOW_GPU0:-0}" != 1 ] && continue
    [ -f $F/claimed_gpu$g ] && continue
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $g)
    if [ "$free" -ge $((need*1024)) ]; then touch $F/claimed_gpu$g; echo $g; return; fi
  done; sleep 120; done; }
python - <<'EOF' || { log "파일럿 PASS 아님 → 본 학습 안 함(사전 등록 §3.1)"; exit 0; }
import json,sys; v=json.load(open("results/teacher_v4_20261203/judge_pilotA_E1000.json"))["verdict"]; sys.exit(0 if v["PASS"] else 1)
EOF
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
fold(){ local f=$1 g
  if [ ! -f $F/sft_$f/DONE ]; then
    g=$(pick 42); log "SFT $f 시작 GPU$g"
    CUDA_VISIBLE_DEVICES=$g python tools/teacher_v4/sft_v4.py --fold $f --data_dir data/vla_teacher/v4 \
      --base results/vla_teacher/merged_fold${f}_qa --max_answer_tokens 1400 --batch 1 --accum 16 --epochs 1 \
      --system data --prev on --max_vram_gb 38 --holdout_every 100000 --save_every 50 --workers 6 --seed 0 \
      --out $F/sft_$f $([ -f $F/sft_$f/latest/trainer_state.pt ] && echo --resume) >> $F/sft_$f.log 2>&1 || { log "SFT $f 실패"; rm -f $F/claimed_gpu$g; return 1; }
    touch $F/sft_$f/DONE; rm -f $F/claimed_gpu$g; log "SFT $f 끝"
  fi
  [ -f $F/merged_$f/config.json ] || CUDA_VISIBLE_DEVICES="" python tools/vla_teacher_v3/merge_v3.py --adapter $F/sft_$f/final --out $F/merged_$f >> $F/merge_$f.log 2>&1
  local vf=$([ $f = A ] && echo B || echo A)
  if ! grep -q "생성 끝" $F/gen_val$vf.log 2>/dev/null; then
    g=$(pick 32); log "val.$vf 생성(교사 $f) GPU$g"
    CUDA_VISIBLE_DEVICES=$g python tools/teacher_v4/gen_v4.py --model $F/merged_$f --tokens $R/val${vf}_tokens.json --split val \
      --out $F/gen_val$vf.jsonl --batch 8 --max_vram_gb 30 >> $F/gen_val$vf.log 2>&1; rm -f $F/claimed_gpu$g
  fi
}
fold A & fold B & wait
cat $F/gen_valA.jsonl $F/gen_valB.jsonl > $F/gen_val_all.jsonl
log "val 판정(1 회, CPU)"; CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 python tools/teacher_v4/score_v4.py --gen $F/gen_val_all.jsonl --split val --tag full_val >> $F/judge.log 2>&1
log "val 판정 끝 $(tail -1 $F/judge.log | cut -c1-400)"
echo "- $(date '+%Y-%m-%d %H:%M') 교사 v4 val 판정 끝: $(tail -1 $F/judge.log | cut -c1-300) (results/teacher_v4_20261203/judge_full_val.json)" >> TODO.md
