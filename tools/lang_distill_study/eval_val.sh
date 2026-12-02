#!/bin/bash
# 수정(2026-11-25): 사용자 지시 "언어 앙상블 교사 상한 val 진단" — 새 파일. 융합 results.pkl 을 1단계 평가 config 그대로(CPU) 채점.
#   사용: bash eval_val.sh <out_dir>   (out_dir/results.pkl → out_dir/ 에 지표, 로그는 out_dir/eval.log 에 덧붙임)
set -u
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source /home1/irteam/data-vol1/hipad_env.sh
export CUDA_VISIBLE_DEVICES="" PYTHONPATH=.
D=$1
echo "[$(date)] 시작 $D" >> $D/eval.log
python tools/eval_from_pkl.py configs/nuscenes/v2_teacher/stage1/test_e3_nuim_ddp4.py $D/results.pkl --eval bbox \
  --cfg-options evaluation.jsonfile_prefix=$D >> $D/eval.log 2>&1
echo "[$(date)] 끝 rc=$?" >> $D/eval.log
