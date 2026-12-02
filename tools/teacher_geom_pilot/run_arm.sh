#!/bin/bash
# 수정(2026-11-25): 사용자 지시 "교사 기하 개선 사전 시험 — 2B·7B 두 갈래" — 새 파일. 한 갈래: 학습 → 생성 → 채점(사전 등록 규칙).
#   사용: setsid nohup bash tools/teacher_geom_pilot/run_arm.sh <arm: q2b|q7b> <gpu> > log 2>&1 &
#   GPU0 이면 HIPAD_ALLOW_GPU0=1 필요, 시작 전 사용 중 VRAM + 예상량 ≤ 90 GB 검사(넘으면 중단).
set -u
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source /home1/irteam/data-vol1/hipad_env.sh
export PYTHONPATH=. TOKENIZERS_PARALLELISM=false
ARM=$1; GPU=$2
case "$GPU" in 1|2) echo "GPU$GPU 사용 금지"; exit 1;; esac
if [ "$GPU" = "0" ] && [ "${HIPAD_ALLOW_GPU0:-0}" != "1" ]; then echo "GPU0 은 HIPAD_ALLOW_GPU0=1 필요"; exit 1; fi
case "$ARM" in
  q2b) BASE=/home1/irteam/data-vol1/src/HiP-AD/ckpts/qwen2-vl-2b; NEED=42; GB=24;;
  q7b) BASE=/home/irteam/.cache/huggingface/hub/models--Qwen--Qwen2-VL-7B-Instruct/snapshots/eed13092ef92e448dd6875b2a00151bd3f7db0ac; NEED=66; GB=24;;
  *) echo "arm?"; exit 1;;
esac
O=results/teacher_geom_pilot_20261125/$ARM
mkdir -p $O
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $GPU)
cap=$([ "$GPU" = "0" ] && echo 90 || echo 140)
if [ $(( used / 1024 + NEED )) -gt $cap ]; then echo "[$(date)] GPU$GPU 사용 ${used} MiB + 예상 ${NEED} GB > ${cap} GB — 시작 안 함"; exit 1; fi
export CUDA_VISIBLE_DEVICES=$GPU
echo "[$(date)] $ARM 학습 시작 GPU$GPU (사용 중 ${used} MiB)"
python tools/teacher_geom_pilot/train_pcg_sft.py --base $BASE --out $O --sample_stride 3 --workers 8 --save_every 100 \
    $( [ -f $O/latest/state.pt ] && echo --resume ) || { echo "[$(date)] 학습 실패 rc=$?"; exit 1; }
echo "[$(date)] $ARM 생성 시작"
python tools/teacher_geom_pilot/gen_pcg.py --run $O --out $O/gen_eval.jsonl --batch $GB || { echo "[$(date)] 생성 실패"; exit 1; }
echo "[$(date)] $ARM 채점"
CUDA_VISIBLE_DEVICES="" python tools/teacher_geom_pilot/eval_pcg.py --pcg $O/gen_eval.jsonl --out $O/eval.json > $O/eval.log 2>&1 \
    || { echo "[$(date)] 채점 실패"; exit 1; }
echo "[$(date)] $ARM 완료"
