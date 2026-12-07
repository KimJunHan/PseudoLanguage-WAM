#!/bin/bash
# 2 차 dense 이어 학습 5 시드: 보고서와 같은 2D 시험 (가드·대향차 줄서기 포함)
cd /workspace/sv; R=report/test_report/results
for s in 0 1 2 3 4; do
  P=ppo+dense+dr+ft+ft2+occl+perc+post+rlag+road_s$s; mkdir -p $R/dense_ft2_s$s
  python3 rl/eval_suite.py --policy $P --out $R/dense_ft2_s$s > $R/dense_ft2_s$s/eval2d.log 2>&1 &
done
wait; chown -R 1000:1000 $R
