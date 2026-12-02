#!/bin/bash
# 수정(2026-11-16): 선택 여유 진단 — 신규 스크립트. GPU0(공용)에서 navtrain 고정 5,000 창 평가 경로 16 모드 덤프: 최종 GRPO full_s0 → 시작점(MCMC SFT s0 EMA).
set -euo pipefail
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1
export HIPAD_DAF_DETERMINISTIC=1 CUDA_VISIBLE_DEVICES=0 HIPAD_ALLOW_GPU0=1
O=results/navsim_headroom_20261116
CFG=configs/navsim/v2_teacher/stage2/test_e3_nuim_gtfilt_vz0_b32.py
python tools/navsim/headroom/dump_eval_modes.py $CFG results/grpo_navsim_vz0_b32_20261112/runs/full_s0/final_ema.pth \
    --out $O/final_full_s0 --n 5000 --workers 6
python tools/navsim/headroom/dump_eval_modes.py $CFG results/hipad_navsim_laq_v2_teacher_stage3_gtfilt_vz0_b32_sft_mcmc_s0/iter_25812_ema.pth \
    --out $O/start_mcmc_s0 --ann $O/final_full_s0/ann_headroom.pkl --workers 6
echo HEADROOM_DUMP_DONE
