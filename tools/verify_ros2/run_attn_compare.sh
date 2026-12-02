#!/bin/bash
# 수정(2026-11-19): 새 파일 — attn_impl_compare.py 실행(공용 GPU0). 인자: [ticks] [clip]
R=/home1/irteam/data-vol1/src/HiP-AD_refactor; O=$R/results/ros2_verify_20261119; N=${1:-30}; CLIP=${2:-AccidentTwoWays_Town12_Route1102_Weather10}
source /home1/irteam/data-vol1/hipad_env.sh; cd $R
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 HIPAD_ALLOW_GPU0=1 HIPAD_DAF_DETERMINISTIC=1
python tools/verify_ros2/attn_impl_compare.py --clip "$CLIP" --ticks "$N" --out $O/attn_compare_${CLIP}_${N}ticks.json
