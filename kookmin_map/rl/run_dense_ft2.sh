#!/bin/bash
# 2 차 dense 이어 학습 (2026-12-03): 대향차 줄서기·구간 앞 대기(onc_yield) 환경, dense 판정 보정 반영. dense 이어 학습 정책에서 시작
cd /workspace/sv/rl
for s in 0 1 2 3 4; do
  nohup python3 train_compare.py --algo ppo --reward_v 6 --seed $s --steps 1000000 --lr 1e-4 \
    --mods dense,dr,ft,ft2,occl,perc,post,rlag,road --init ppo+dense+dr+ft+occl+perc+post+rlag+road_s$s \
    > runs_v6/ppo_dense_ft2_s$s.log 2>&1 &
done
wait
