#!/bin/bash
# 수정(2026-11-17): 새 파일 — 뱅크 초기화 진단 1회 추론(체인 navtest 평가와 같은 결정적 절차: HIPAD_DAF_DETERMINISTIC=1, cudnn_benchmark=False).
#   사용: run_one.sh <GPU> <config> <ckpt> <out_dir> <reset True|False> [추가 cfg-options...]
#   GPU2 금지, GPU0 은 HIPAD_ALLOW_GPU0=1 필요. dataloader 워커 8(config 12 → 8; 순차 표본 순서는 그대로).
set -eo pipefail
GPU=$1 CFG=$2 CK=$3 OUT=$4 RESET=$5; shift 5
[ "$GPU" = 2 ] && { echo "GPU2 금지"; exit 1; }
[ "$GPU" = 0 ] && [ "${HIPAD_ALLOW_GPU0:-0}" != 1 ] && { echo "GPU0 은 HIPAD_ALLOW_GPU0=1 필요"; exit 1; }
source /home1/irteam/data-vol1/hipad_env.sh
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
PY=/home1/irteam/data-vol1/anaconda3/envs/hipad_bw/bin/python
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}   # scripts/common.sh 와 같음
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=8 PYTHONPATH=. HIPAD_DAF_DETERMINISTIC=1
export BANKRESET_COUNT_JSON=$OUT/bank_reset_counts.json
mkdir -p "$OUT"
[ -e "$OUT/.done" ] && { echo "$OUT 이미 완료"; exit 0; }
echo "$(date) GPU$GPU cfg=$CFG ckpt=$CK reset=$RESET extra=[$*]" > "$OUT/cmd.txt"
$PY tools/diag/bankreset_20261117/test_bankreset.py "$CFG" "$CK" --eval bbox \
    --cfg-options evaluation.jsonfile_prefix="$OUT" cudnn_benchmark=False data.workers_per_gpu=8 \
    model.reset_bank_on_scene_change=$RESET "$@" > "$OUT/eval_$(date +%m%d_%H%M).log" 2>&1
touch "$OUT/.done"
