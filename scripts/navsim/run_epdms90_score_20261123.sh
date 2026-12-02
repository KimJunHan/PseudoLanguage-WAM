#!/bin/bash
# 신규(2026-11-23): navtest EPDMS ≥ 90 작업 — 추가 덤프의 16 후보 채점(CPU, navtrain 지표 캐시, score_chain_states.py 그대로).
#   덤프 폴더마다 DONE 이 생기면 채점(워커 12). 동시에 최대 4 폴더. 실행은 사본으로. 로그는 >>.
set -uo pipefail
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source scripts/navsim/navsim_env.sh >/dev/null 2>&1
W=results/navsim_epdms90_20261123
L=$W/score_chain.log
log() { echo "[$(date '+%F %T')] $*" >> $L; }
score() {
  local n=$1
  until [ -f $W/dump/$n/DONE ]; do
    if grep -q -E "DUMP_STAGE[12]_FAILED" $W/dump_chain.log 2>/dev/null; then log "$n 덤프 실패 — 채점 안 함"; return 1; fi
    sleep 60
  done
  [ -f $W/dump/$n/score/scores.npz ] && { log "$n 이미 채점됨"; return 0; }
  log "$n 채점 시작"
  $NAVSIM_PY tools/navsim/ec_consistency/score_chain_states.py --modes $W/dump/$n/modes.npz --out $W/dump/$n/score --workers 12 >> $W/dump/$n.score.log 2>&1
  local rc=$?; log "$n 채점 종료 rc=$rc"; return $rc
}
RC=0
score s0_tunenew_a & A=$!; score s0_tunenew_b & B=$!; score s1_held & C=$!; score s2_held & D=$!
for p in $A $B $C $D; do wait $p || RC=1; done
score s1_tune_a & A=$!; score s1_tune_b & B=$!; score s2_tune_a & C=$!; score s2_tune_b & D=$!
for p in $A $B $C $D; do wait $p || RC=1; done
[ $RC = 0 ] && echo SCORE_ALL_DONE >> $L || echo SCORE_FAILED >> $L
