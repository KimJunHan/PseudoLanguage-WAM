#!/bin/bash
# 수정(2026-12-02): 사용자 지시 "교사 3D 공간 인지 개선" — 새 파일. 사전 등록 = docs/teacher_spatial_improve_20261202.md §5 (해시 PREREG.sha256).
# 사용: run_tsi_arm.sh <ARM grpo|geo> <GPU> <NEED_GB>
#   grpo: 검증 가능한 기하 보상 GRPO(시작점 = MF-PCG 1F SFT 파일럿) 200 step → E 탐욕 생성(eval_1F)
#   geo : 기하 특징 사전 계산 → GeoPE SFT(파일럿 1F 와 같은 조리법) → E 생성 real + shuffle(동시)
# 여유 메모리 < NEED_GB 면 기다린다(남의 작업을 밀어내지 않음). GPU1 금지. 중지 파일 results/teacher_spatial_improve_20261202/STOP.
# 실행은 이 파일의 사본으로(실행 중 스크립트 무수정 규칙).
set -euo pipefail
ARM=$1; GPU=$2; NEED=${3:-45}
[ "$GPU" = "1" ] && { echo "GPU1 금지"; exit 2; }
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
R=results/teacher_spatial_improve_20261202
OUT=$R/arm_$ARM; mkdir -p $OUT
LOG=$OUT/run.log
log(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $LOG; }
free_gb(){ nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits -i $GPU | awk -F', ' '{print int(($1-$2)/1024)}'; }
wait_mem(){ while [ "$(free_gb)" -lt "$1" ]; do [ -f $R/STOP ] && { log "STOP"; exit 0; }; sleep 120; done; }
export CUDA_VISIBLE_DEVICES=$GPU HIPAD_ALLOW_GPU0=1 OMP_NUM_THREADS=4
EV=results/teacher_geom_accuracy_20261201/mf_data/eval_1F.jsonl
if [ "$ARM" = "grpo" ]; then
  if [ ! -f $OUT/train/final/done.json ]; then
    wait_mem $NEED; log "GRPO 학습 시작 GPU=$GPU 여유 $(free_gb) GB"
    python tools/teacher_spatial_improve/grpo_mfpcg.py --out $OUT/train --steps 200 --prompts 8 --group 8 --temperature 1.0 \
       --max_new_tokens 4588 --lr 2e-5 --warmup 10 --beta 0.04 --r 16 --alpha 32 --micro 8 --seed 0 --save_every 10 --resume >> $OUT/train.log 2>&1
    log "GRPO 학습 끝 $(tail -1 $OUT/train/train_log.jsonl)"
  fi
  [ -f $R/STOP ] && { log STOP; exit 0; }
  wait_mem 30; log "E 생성 시작"
  python tools/teacher_spatial_improve/gen_grpo_eval.py --grpo_run $OUT/train --rows $EV --out $OUT/gen_eval_1F.jsonl --batch 48 >> $OUT/gen.log 2>&1
  log "E 생성 끝"
elif [ "$ARM" = "geo" ]; then
  if [ ! -f $R/geo_feats/index.json ]; then
    wait_mem 10; log "기하 특징 사전 계산"
    python tools/teacher_spatial_improve/precompute_geo.py >> $OUT/precompute.log 2>&1
  fi
  if [ ! -f $OUT/train/final/done.json ]; then
    wait_mem $NEED; log "GeoPE SFT 시작 GPU=$GPU 여유 $(free_gb) GB"
    python tools/teacher_spatial_improve/train_wm_sft_geo.py --data results/teacher_geom_accuracy_20261201/mf_data/train_1F.jsonl \
       --out $OUT/train --pixels 363776 --epochs 1 --batch 8 --accum 2 --lr 2e-4 --r 64 --alpha 128 --seed 0 --workers 6 \
       --save_every 200 --resume >> $OUT/train.log 2>&1
    log "GeoPE SFT 끝 $(tail -1 $OUT/train/train_log.jsonl)"
  fi
  [ -f $R/STOP ] && { log STOP; exit 0; }
  pids=()
  for M in real shuffle; do
    wait_mem 30; log "E 생성 시작 $M"
    python tools/teacher_spatial_improve/gen_geo_eval.py --run $OUT/train --rows $EV --geo_mode $M --out $OUT/gen_eval_1F_$M.jsonl --batch 48 >> $OUT/gen_$M.log 2>&1 &
    pids+=($!); sleep 120
  done
  for p in "${pids[@]}"; do wait $p; done
  log "E 생성 끝"
else
  echo "ARM?"; exit 2
fi
