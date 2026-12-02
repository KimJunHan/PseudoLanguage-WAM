#!/bin/bash
# 수정(2026-11-17): 안전 판정 필터 navtest·navhard 적용(공식 채점) — 신규 스크립트. 검토 2 회 뒤 실행(사용자 지시). 모델·기존 평가 폴더 무수정.
#   시드 s ∈ {0,1} × 분할 {navtest, navhard}: ① dump_eval_split(체인과 같은 경로, 기준 navsim_pred.pkl 과 전 token 비트 일치 단언)
#   ② apply_split(그 시드의 navtrain 헤드·규칙, 선택 없음) → evaluation/grpo_navsim_safe_20261116/full_s{s}[_navhard]_safetyfilter/navsim_pred.pkl
#   ③ 체인과 같은 공식 채점 스크립트(navtest: tools/navsim/run_navsim_eval_cpu8.sh, navhard: scripts/navsim/run_navhard_eval_cpu8.sh).
#   GPU: 0 = navtest s0, 1 = navtest s1, 3 = navhard s0 → navhard s1. 덤프 워커 6 × 3 = 18. 채점 스레드 8.
#   수정(2026-11-17, 검토 반영): ① 헤드 대기 중 실패 표식·rule_chosen.json 누락이면 오류 종료 ② 하위 작업 종료 코드 확인(실패 → SAFETY_FILTER_APPLY_FAILED)
#   ③ s1 체인 덤프(워커 21)가 끝난 뒤(DUMP_DONE)에만 덤프 시작 — 데이터 워커 합 ≤ 24 ④ 적용 단계에 navtrain 보류 비교 분포(--compare-dir) 기록.
set -uo pipefail
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1
export HIPAD_DAF_DETERMINISTIC=1
W=results/navsim_safety_filter_apply_20261117
EV=evaluation/grpo_navsim_safe_20261116
TCFG=configs/navsim/v2_teacher/stage2/test_e3_nuim_gtfilt_vz0_b32.py
L=$W/chain.log
mkdir -p $W
log() { echo "[$(date '+%F %T')] $*" >> $L; }
S1C=results/navsim_safety_scorer_safe_s1_20261117/chain.log
until grep -q "DUMP_DONE" $S1C 2>/dev/null; do
  grep -q "S1_SAFETY_FAILED" $S1C 2>/dev/null && { log "s1 체인 실패 — 중단"; echo SAFETY_FILTER_APPLY_FAILED >> $L; exit 1; }
  sleep 60
done
log "s1 덤프 끝(DUMP_DONE) → navtest·navhard 덤프 시작"
heads_of() { [ "$1" = 0 ] && echo results/navsim_safety_scorer_safe_20261117 || echo results/navsim_safety_scorer_safe_s1_20261117; }
job() {  # $1 seed $2 split $3 gpu
  local s=$1 sp=$2 g=$3 ck=results/grpo_navsim_safe_20261116/runs/full_s$1/final_ema.pth
  local evd cfg new
  if [ $sp = navtest ]; then evd=$EV/full_s$s; cfg=$TCFG; new=$EV/full_s${s}_safetyfilter
  else evd=$EV/full_s${s}_navhard; cfg=$evd/navhard_test_cfg.py; new=$EV/full_s${s}_navhard_safetyfilter; fi
  local dump=$W/${sp}_s${s}_dump
  if [ ! -f $dump/DONE ]; then
    if [ $g = 0 ]; then env CUDA_VISIBLE_DEVICES=0 HIPAD_ALLOW_GPU0=1 python tools/navsim/safety_scorer/dump_eval_split.py $cfg $ck --ref-pred $evd/navsim_pred.pkl --out $dump --workers 6 > $W/${sp}_s${s}_dump.log 2>&1
    else env CUDA_VISIBLE_DEVICES=$g HEADROOM_ALLOW_GPU=$g python tools/navsim/safety_scorer/dump_eval_split.py $cfg $ck --ref-pred $evd/navsim_pred.pkl --out $dump --workers 6 > $W/${sp}_s${s}_dump.log 2>&1; fi
    [ -f $dump/DONE ] || { log "실패: $sp s$s 덤프(비트 불일치 포함 — 로그 확인)"; return 1; }
  fi
  local H=$(heads_of $s)
  while true; do
    if grep -q "S1_SAFETY_FAILED\|SAFE_HEADS_FAILED" $H/chain.log $H/heads_chain.log 2>/dev/null; then log "실패: s$s 헤드 체인 실패 표식"; return 1; fi
    if grep -q "S1_SAFETY_DONE\|SAFE_HEADS_DONE" $H/chain.log $H/heads_chain.log 2>/dev/null; then
      [ -f $H/rule_chosen.json ] && [ -f $H/heads_x/heads.pt ] && break
      log "실패: s$s 헤드 체인 완료 표식인데 rule_chosen.json/heads.pt 없음"; return 1
    fi
    sleep 120
  done
  if [ ! -f $new/navsim_pred.pkl ]; then
    CUDA_VISIBLE_DEVICES="" python tools/navsim/safety_scorer/apply_split.py --modes-dir $dump --ref-pred $evd/navsim_pred.pkl \
        --heads $H/heads_x/heads.pt --rule-json $H/rule_chosen.json --out-dir $new --compare-dir $H/heldout_0_5000 > $W/${sp}_s${s}_apply.log 2>&1 || { log "실패: $sp s$s 적용"; return 1; }
  fi
  if [ $sp = navtest ]; then
    ( source scripts/navsim/navsim_env.sh && bash tools/navsim/run_navsim_eval_cpu8.sh $new/navsim_pred.pkl $new/epdms data/infos/navsim_20261019/navsim_navtest.pkl ) > $W/${sp}_s${s}_score.log 2>&1
  else
    bash scripts/navsim/run_navhard_eval_cpu8.sh $new/navsim_pred.pkl $new/epdms data/infos/navsim_navhard_20261105/navsim_navhard_two_stage.pkl > $W/${sp}_s${s}_score.log 2>&1
  fi || { log "실패: $sp s$s 채점"; return 1; }
  log "완료: $sp s$s → $new/epdms"
}
( job 0 navtest 0 ) & P0=$!
( job 1 navtest 1 ) & P1=$!
( job 0 navhard 3 && job 1 navhard 3 ) & P3=$!
wait $P0; R0=$?; wait $P1; R1=$?; wait $P3; R3=$?
log "종료 코드 navtest_s0=$R0 navtest_s1=$R1 navhard=$R3"
if [ $R0 = 0 ] && [ $R1 = 0 ] && [ $R3 = 0 ]; then echo SAFETY_FILTER_APPLY_DONE >> $L; else echo SAFETY_FILTER_APPLY_FAILED >> $L; exit 1; fi
