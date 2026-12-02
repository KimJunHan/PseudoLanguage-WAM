#!/bin/bash
# 수정(2026-11-26): 사용자 지시 "DN 관문" — 스모크(두 갈래 각 SMOKE_ITERS micro-iter, 누적 4 → optimizer step SMOKE_ITERS/4).
#   목적: 충돌·NaN 없음, 메모리, 속도(s/iter) 실측 → 일정·비용 확정(docs/nusc_dn_gate_20261126.md §3). GPU0 단독.
set -u
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source /home1/irteam/data-vol1/hipad_env.sh
export CUDA_VISIBLE_DEVICES=0 HIPAD_ALLOW_GPU0=1 PYTHONPATH=.
N=${SMOKE_ITERS:-80}
OUT=results/nusc_dn_gate_20261126/smoke
mkdir -p $OUT
for arm in off on; do
  wd=$OUT/$arm
  rm -rf "$wd"; mkdir -p "$wd"
  echo "[$(date '+%F %T')] smoke $arm 시작 ($N iter)"
  python tools/train.py configs/nuscenes/v2_teacher/stage1/dn_gate/arm_$arm.py --no-validate --work-dir "$wd" --seed 0 \
    --cfg-options runner.max_iters=$N log_config.interval=10 checkpoint_config.interval=100000 > "$wd/stdout.log" 2>&1
  echo "[$(date '+%F %T')] smoke $arm 끝 rc=$?"
done
