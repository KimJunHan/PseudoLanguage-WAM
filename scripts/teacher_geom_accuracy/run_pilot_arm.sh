#!/bin/bash
# 수정(2026-12-01): 사용자 지시 "교사 SFT 파일럿 1F vs 4F(+섞은 프레임)" — 새 파일. 사전 등록 = docs/teacher_geom_accuracy_20261201.md §4.2.
# 사용: run_pilot_arm.sh <ARM 4F|1F> <GPU> <NEED_GB>
#   1) 여유 메모리 검사(nvidia-smi, 여유 < NEED_GB 면 대기 — 남의 작업을 밀어내지 않음)
#   2) 학습(tools/teacher_world_model/wm_pilot/train_wm_sft.py 그대로: fp32·정확 SDPA·LoRA r64·1 에폭·final 고정, 재개 가능)
#   3) E 생성(gen_wm_fast 그대로, 탐욕·끝난 행 제거). 4F 는 eval_4F 와 eval_4F_shuf 를 같은 GPU 에서 동시에 2 프로세스.
#   중지 파일 results/teacher_geom_accuracy_20261201/STOP 가 생기면 다음 단계로 가지 않는다.
set -euo pipefail
ARM=$1; GPU=$2; NEED=${3:-40}
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
R=results/teacher_geom_accuracy_20261201
D=$R/mf_data
OUT=$R/pilot_$ARM
mkdir -p $OUT
LOG=$OUT/run.log
log(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $LOG; }
free_gb(){ nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits -i $GPU | awk -F', ' '{print int(($1-$2)/1024)}'; }
wait_mem(){ while [ "$(free_gb)" -lt "$1" ]; do [ -f $R/STOP ] && { log "STOP"; exit 0; }; sleep 60; done; }
MAXNEW=$(python -c "import json;print(json.load(open('$D/stats.json'))['max_new_tokens'])")
export CUDA_VISIBLE_DEVICES=$GPU HIPAD_ALLOW_GPU0=1 OMP_NUM_THREADS=4
if [ ! -f $OUT/train/final/done.json ]; then
  wait_mem $NEED
  log "학습 시작 ARM=$ARM GPU=$GPU 여유 $(free_gb) GB"
  python tools/teacher_world_model/wm_pilot/train_wm_sft.py --data $D/train_$ARM.jsonl --out $OUT/train --pixels 363776 \
     --epochs 1 --batch 8 --accum 2 --lr 2e-4 --r 64 --alpha 128 --seed 0 --workers 6 --save_every 200 --resume >> $OUT/train.log 2>&1
  log "학습 끝 $(tail -1 $OUT/train/train_log.jsonl)"
fi
[ -f $R/STOP ] && { log "STOP"; exit 0; }
if [ "$ARM" = "4F" ]; then SETS="eval_4F eval_4F_shuf"; else SETS="eval_1F"; fi
pids=()
for S in $SETS; do
  wait_mem 30
  log "생성 시작 $S 여유 $(free_gb) GB"
  python tools/teacher_world_model/wm_pilot/gen_wm_fast.py --run $OUT/train --rows $D/$S.jsonl --out $OUT/gen_$S.jsonl \
     --batch 48 --max_new_tokens $MAXNEW >> $OUT/gen_$S.log 2>&1 &
  pids+=($!); sleep 120
done
for p in "${pids[@]}"; do wait $p; done
log "생성 끝 $SETS"
