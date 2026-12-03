#!/bin/bash
# 수정(2026-12-03): 센서 감독 교사 v4HS SFT 스모크 — 새 파일. 본 조리법 그대로(누적 16) --max_steps STEPS, hold-out 20 표본만(스모크 전용).
#  사용: G=<gpu> FOLD=<A|B> STEPS=2 bash scripts/teacher_v4hs/smoke_sft_v4hs.sh
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
O=results/teacher_v4hs_20261203/smoke_sft_$FOLD
CUDA_VISIBLE_DEVICES=$G HIPAD_ALLOW_GPU0=$([ "$G" = 0 ] && echo 1 || echo 0) python tools/teacher_v4hs/run_sft_v4hs.py --fold $FOLD --data_dir data/vla_teacher/v4 \
  --base results/vla_teacher/merged_fold${FOLD}_qa --max_answer_tokens 1400 --batch 1 --accum 16 --epochs 1 \
  --system data --prev on --max_vram_gb 38 --holdout_every 100000 --save_every 50 --workers 6 --seed 0 \
  --max_steps ${STEPS:-2} --max_holdout_samples 20 --out $O
