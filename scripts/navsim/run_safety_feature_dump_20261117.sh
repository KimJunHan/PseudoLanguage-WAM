#!/bin/bash
# 수정(2026-11-17): 안전 판정 채점기 특징·라벨 입력 덤프 — 신규 스크립트. GPU0 에서 두 조각 병렬(데이터 워커 5 + 5 ≤ 12).
#   조각 A: 보류 5,000(sha256 순 0..4999 = tokens_5000) → 학습 [5000, 17500).  조각 B: 학습 [17500, 35000).  체크포인트 = 최종 GRPO full_s0 EMA.
set -euo pipefail
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1
export HIPAD_DAF_DETERMINISTIC=1 CUDA_VISIBLE_DEVICES=0 HIPAD_ALLOW_GPU0=1
O=results/navsim_safety_scorer_20261117
mkdir -p $O
CFG=configs/navsim/v2_teacher/stage2/test_e3_nuim_gtfilt_vz0_b32.py
CK=results/grpo_navsim_vz0_b32_20261112/runs/full_s0/final_ema.pth
HO=results/navsim_headroom_20261116/tokens_5000.npz
T="python tools/navsim/headroom/dump_eval_features.py $CFG $CK --heldout-tokens $HO --workers 5"
( $T --out $O/heldout_0_5000 --start 0 --count 5000 && $T --out $O/train_5000_17500 --start 5000 --count 12500 ) > $O/shard_a.log 2>&1 &
PA=$!
$T --out $O/train_17500_35000 --start 17500 --count 17500 > $O/shard_b.log 2>&1 &
PB=$!
wait $PA; RA=$?
wait $PB; RB=$?
echo "SAFETY_FEATURE_DUMP_DONE a=$RA b=$RB"
