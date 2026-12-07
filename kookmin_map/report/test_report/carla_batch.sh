#!/bin/bash
# 보고서용 CARLA 시험 일괄 (최종·dense 이어 학습·PID × 기본·dense), 지점별 + 자동 재시작은 carla_run.sh
cd /workspace/sv
for T in final_s0:hybrid30c:ppo+dr+ft+occl+perc+post+rlag+road_s0 dense_ft_s0:hybrid30c:ppo+dense+dr+ft+occl+perc+post+rlag+road_s0 pid:base; do
  tag=${T%%:*}; pol=${T#*:}
  bash report/test_report/carla_run.sh $tag $pol carla; bash report/test_report/carla_run.sh $tag $pol carla_dense --dense
done
chown -R 1000:1000 report/test_report/results
