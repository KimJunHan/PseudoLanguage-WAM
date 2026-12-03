#!/bin/bash
# 수정(2026-12-03): 실행 사본 — 원본 tools/teacher_mfhead/ (편집 금지, 실행 중)
# 수정(2026-12-03): 교사 mfhead 전체 체인(사본 tools/teacher_mfhead_run/ 에서 실행) — 학습 → hold-out 추론 → τ → val 추론(1 회) → 판정.
set -euo pipefail
source /home1/irteam/data-vol1/hipad_env.sh
export HIPAD_ALLOW_GPU0=1 CUDA_VISIBLE_DEVICES=0
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
C=tools/teacher_mfhead_run
R=results/teacher_mfhead_20261203
python $C/train_mfhead.py train --out $R/run
python $C/train_mfhead.py infer --out $R/run --split holdout
python $C/score_mfhead.py --mode tau --head $R/run/head_holdout.pkl --split train --tag mfhead --jobs 32
python $C/train_mfhead.py infer --out $R/run --split val
python $C/score_mfhead.py --mode judge --head $R/run/head_val.pkl --split val --tag mfhead_val --tau_json $R/tau_mfhead.json --jobs 32 \
  --student cam=results/eval_prevfinal_m0_ema_det_sel_scenereset/results_nusc.json \
            cam_radar=results/eval_hipad_nusc_token_radar_e3_nuim_stage3_sft_mcmc_s0_ema_det_sel/results_nusc.json \
            cam_lidar=results/eval_hipad_nusc_token_lidar_e3_nuim_stage3_sft_mcmc_s0_ema_det_sel/results_nusc.json
echo "체인 끝 $(date)"
