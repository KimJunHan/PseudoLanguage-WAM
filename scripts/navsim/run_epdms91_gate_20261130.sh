#!/bin/bash
# 신규(2026-11-30): NAVSIM EPDMS ≥ 91 tune 관문(docs/navsim_epdms91_20261130.md §0) — 에이전트 재덤프 끝 → 특징 → 코드 경로 스모크 → tune 3 시드 → 관문 판정.
#   CPU 만(≤ 16 스레드, nice 10). held·navtest·navhard 를 읽지 않는다. 실행은 사본으로: results/navsim_epdms91_20261130/run_gate.<시각>.sh
set -u
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source scripts/navsim/navsim_env.sh >/dev/null 2>&1
export CUDA_VISIBLE_DEVICES="" PYTHONPATH=.
W=results/navsim_epdms91_20261130
AD=$W/agentdump
log() { echo "[$(date '+%F %T')] $*" | tee -a $W/run_gate.log; }
stop() { [ -f $W/STOP ] && { log "STOP 파일 → 중지"; echo GATE_STOPPED >> $W/run_gate.log; exit 3; }; return 0; }
log "=== 관문 체인 시작: 덤프 끝 대기 ==="
until grep -q AGENTDUMP_ALL_DONE $AD/run.log 2>/dev/null; do
  stop
  if grep -qE "AGENTDUMP_(STAGE1_FAILED|STOPPED|DEVLOST)" $AD/run.log 2>/dev/null; then log "덤프 실패/중지 → 관문 중지"; echo GATE_DUMP_FAILED >> $W/run_gate.log; exit 1; fi
  sleep 300
done
log "덤프 끝 → 에이전트 특징(6 폴더, 각 2 스레드)"
for s in 0 1 2; do for h in a b; do
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 nice -n 10 $NAVSIM_PY tools/navsim/epdms91/agfeat.py $AD/s${s}_$h > $W/agfeat_s${s}_$h.log 2>&1 &
done; done
wait
for s in 0 1 2; do for h in a b; do [ -f $AD/s${s}_$h/agfeat.npz ] || { log "agfeat s${s}_$h 실패"; echo GATE_AGFEAT_FAILED >> $W/run_gate.log; exit 1; }; done; done
stop
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
log "코드 경로 스모크(로그 앞 15 개, 판정에 안 씀)"
nice -n 10 $NAVSIM_PY tools/navsim/epdms91/tune_ag.py --model cur --variants ref pcm_ag pcm_ag_lang heads_ag_pcm --thetas 0 --smoke 15 --out $W/smoke_tune > $W/smoke_tune.log 2>&1
grep -q TUNE_AG_DONE $W/smoke_tune.log || { log "스모크 실패"; echo GATE_SMOKE_FAILED >> $W/run_gate.log; exit 1; }
stop
log "tune 3 시드(8 + 8 스레드)"
nice -n 10 $NAVSIM_PY tools/navsim/epdms91/tune_ag.py --model cur --variants ref pool_ctx_map pcm_ag pcm_ag_lang --out $W/tune_a > $W/tune_a.log 2>&1 &
nice -n 10 $NAVSIM_PY tools/navsim/epdms91/tune_ag.py --model cur --variants heads_ag_pcm --out $W/tune_b > $W/tune_b.log 2>&1 &
wait
grep -q TUNE_AG_DONE $W/tune_a.log && grep -q TUNE_AG_DONE $W/tune_b.log || { log "tune 실패"; echo GATE_TUNE_FAILED >> $W/run_gate.log; exit 1; }
OMP_NUM_THREADS=8 nice -n 10 $NAVSIM_PY tools/navsim/epdms91/decide_ag.py $W $W/tune_a/grid.json $W/tune_b/grid.json --g1 $W/tune_b > $W/decide.log 2>&1
cat $W/decide.log >> $W/run_gate.log
echo GATE_ALL_DONE >> $W/run_gate.log
log "=== 관문 체인 끝 ==="
