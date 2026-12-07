#!/bin/bash
# dense(판정 대상 물체 추가) 시나리오 혼합 70 % 로 최종 정책(ppo+dr+ft+occl+perc+post+rlag+road_s*)을 이어 학습 (2026-12-02)
cd /workspace/sv/rl
for s in 0 1 2 3 4; do
  nohup python3 train_compare.py --algo ppo --reward_v 6 --seed $s --steps 1500000 --lr 1e-4 \
    --mods dense,dr,ft,occl,perc,post,rlag,road --init ppo+dr+ft+occl+perc+post+rlag+road_s$s \
    > runs_v6/ppo_dense_ft_s$s.log 2>&1 &
done
wait
