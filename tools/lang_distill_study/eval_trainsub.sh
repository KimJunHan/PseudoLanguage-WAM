#!/bin/bash
# 수정(2026-11-25): 사용자 지시 "언어 앙상블 교사 상한 train 부분집합 측정" — 새 파일. tools/nusc_trainsub_eval.py eval 그대로(CPU).
#   사용: bash eval_trainsub.sh <out_dir>  (out_dir/{results.pkl,meta.json}) — 로그는 out_dir/eval.log 에 덧붙임
set -u
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source /home1/irteam/data-vol1/hipad_env.sh
export CUDA_VISIBLE_DEVICES="" PYTHONPATH=.
D=$1
echo "[$(date)] 시작 $D" >> $D/eval.log
python tools/nusc_trainsub_eval.py eval --out $D >> $D/eval.log 2>&1
echo "[$(date)] 끝 rc=$?" >> $D/eval.log
