#!/bin/bash
# dense 이어 학습 정책 5 시드: 하이브리드 2D 평가 (dense / 기본), 50 시드 × 8 종
cd /workspace/sv
for s in 0 1 2 3 4; do
  P=ppo+dense+dr+ft+occl+perc+post+rlag+road_s$s
  python3 rl/eval_hybrid.py $P 50 30 perc cap dense > rl/runs_v6/$P/hyb_dense${TAG}.log 2>&1 &
  [ -n "$DENSE_ONLY" ] || python3 rl/eval_hybrid.py $P 50 30 perc cap > rl/runs_v6/$P/hyb_base.log 2>&1 &
done
wait
