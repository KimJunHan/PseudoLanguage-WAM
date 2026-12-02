#!/bin/bash
# 수정(2026-11-26): 사용자 지시 "지도 — 언어 기반 확산" — 주 자료 탐침·진단 자동 실행(CPU 만, 새 파일).
#   DN 관문 끔 갈래 시드 0 추론(175 장면, 525 장면 학습 모델)이 끝나면 docs/nusc_map_lang_diffusion_20261126.md §2 규칙 그대로 측정한다.
set -u
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source /home1/irteam/data-vol1/hipad_env.sh
export CUDA_VISIBLE_DEVICES="" PYTHONPATH=.
ROOT=results/nusc_map_lang_diffusion_20261126
P=results/nusc_dn_gate_20261126/eval_off_s0
while [ ! -f $P/meta.json ]; do sleep 300; done
sleep 60
echo "[$(date '+%F %T')] 주 자료 진단·탐침 시작 ($P)" | tee -a $ROOT/run.log
python tools/nusc_map_diffusion/map_probe.py diag --pred $P/results.pkl --out $ROOT/diag_off_s0.json --workers 16 > $ROOT/diag_off_s0.log 2>&1 \
  && echo "[$(date '+%F %T')] 진단 끝 $ROOT/diag_off_s0.json" | tee -a $ROOT/run.log || echo "[$(date '+%F %T')] 진단 실패" | tee -a $ROOT/run.log
python tools/nusc_map_diffusion/map_probe.py probe --pred $P/results.pkl --out $ROOT/probe_off_s0.json --workers 16 > $ROOT/probe_off_s0.log 2>&1 \
  && echo "[$(date '+%F %T')] 탐침 끝 $ROOT/probe_off_s0.json PASS=$(python -c "import json;print(json.load(open('$ROOT/probe_off_s0.json'))['PASS'])")" | tee -a $ROOT/run.log \
  || echo "[$(date '+%F %T')] 탐침 실패" | tee -a $ROOT/run.log
