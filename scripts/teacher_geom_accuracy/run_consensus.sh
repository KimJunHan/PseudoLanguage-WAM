#!/bin/bash
# 수정(2026-12-01): 사용자 지시 "1 단계 다중 표본 합의(추론만)" — 새 파일. 사전 등록 = docs/teacher_geom_accuracy_20261201.md §4.1.
# 사용: run_consensus.sh <GPU> <SHARD i/n> [NEED_GB]  — 같은 집합 SE 를 n 조각으로 나눠 여러 GPU/프로세스에서.
set -euo pipefail
GPU=$1; SH=$2; NEED=${3:-30}
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
R=results/teacher_geom_accuracy_20261201
O=$R/consensus; mkdir -p $O
tag=${SH/\//of}
free_gb(){ nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits -i $GPU | awk -F', ' '{print int(($1-$2)/1024)}'; }
while [ "$(free_gb)" -lt "$NEED" ]; do [ -f $R/STOP ] && exit 0; sleep 60; done
export CUDA_VISIBLE_DEVICES=$GPU HIPAD_ALLOW_GPU0=1 OMP_NUM_THREADS=4
echo "[$(date '+%m-%d %H:%M:%S')] 시작 GPU=$GPU shard=$SH 여유 $(free_gb) GB" >> $O/run.log
python tools/teacher_geom_accuracy/consensus_sample.py --set SE --n 16 --temperature 1.0 --batch 2 --shard $SH \
   --out $O/samples_$tag.jsonl >> $O/sample_$tag.log 2>&1
echo "[$(date '+%m-%d %H:%M:%S')] 끝 shard=$SH" >> $O/run.log
