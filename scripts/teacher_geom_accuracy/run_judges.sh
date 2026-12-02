#!/bin/bash
# 수정(2026-12-01): 사용자 지시 "판정 자동화(사전 등록 규칙 그대로)" — 새 파일. CPU 만.
# 1 단계: 표집 두 조각 끝 → S 선택(select) → E 판정(judge) → 대조(control, 보고만).
# 2 단계: 4F·1F 생성 끝 → eval_mf.py(판정 §4.2).
set -uo pipefail
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
R=results/teacher_geom_accuracy_20261201; L=$R/judges.log
log(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $L; }
export OMP_NUM_THREADS=4
c1=0; c2=0
while true; do
  [ -f $R/STOP ] && { log STOP; exit 0; }
  if [ $c1 = 0 ] && [ "$(grep -c '끝 shard' $R/consensus/run.log 2>/dev/null)" = 2 ]; then
    log "1 단계 표집 끝 → select"
    nice -n 10 python tools/teacher_geom_accuracy/consensus_vote.py --mode select --samples $R/consensus/samples_0of2.jsonl $R/consensus/samples_1of2.jsonl >> $R/consensus/vote.log 2>&1
    log "select 끝 → judge"
    nice -n 10 python tools/teacher_geom_accuracy/consensus_vote.py --mode judge --samples $R/consensus/samples_0of2.jsonl $R/consensus/samples_1of2.jsonl >> $R/consensus/vote.log 2>&1
    nice -n 10 python tools/teacher_geom_accuracy/consensus_vote.py --mode control --samples $R/consensus/samples_0of2.jsonl $R/consensus/samples_1of2.jsonl >> $R/consensus/vote.log 2>&1
    log "1 단계 판정 끝 $(python -c "import json;print(json.load(open('$R/consensus/judge.json'))['verdict'])" 2>&1)"
    c1=1
  fi
  if [ $c2 = 0 ] && grep -q "생성 끝" $R/pilot_4F/run.log 2>/dev/null && grep -q "생성 끝" $R/pilot_1F/run.log 2>/dev/null; then
    log "2 단계 생성 끝 → eval_mf"
    nice -n 10 python tools/teacher_geom_accuracy/eval_mf.py --arm4 $R/pilot_4F/gen_eval_4F.jsonl --arm1 $R/pilot_1F/gen_eval_1F.jsonl \
       --shuf $R/pilot_4F/gen_eval_4F_shuf.jsonl --tag pilot >> $R/eval_mf.log 2>&1
    log "2 단계 판정 끝 $(python -c "import json;print(json.load(open('$R/mf_judge_pilot.json'))['verdict'])" 2>&1 | cut -c1-600)"
    c2=1
  fi
  [ $c1 = 1 ] && [ $c2 = 1 ] && exit 0
  sleep 120
done
