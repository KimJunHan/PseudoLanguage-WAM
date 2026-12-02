#!/bin/bash
# 신규(2026-12-01): NAVSIM EPDMS ≥ 91 — pcm_ag_lang θ0 의 navtest·navhard 적용·채점(사용자 승인 12-01 09:3x, docs/navsim_epdms91_20261130.md §5).
#   run_epdms90_apply_20261123.sh 의 절차를 따름. 실행은 사본으로. CPU 만.
#   PHASE=apply : apply_ag_split.py 로 navsim_pred.pkl 만 만든다(정답 안 읽음). 독립 검토 2 회는 이 산출과 코드를 본다.
#   PHASE=score : 검토 통과 뒤에만(EPDMS91_SCORE_APPROVED=1). 공식 채점(기존 체인과 같은 스크립트) 1 회 + compare_ag.py(기존 최종 대비).
#   산출: evaluation/grpo_navsim_safe_20261116/full_s{s}[_navhard]_safetyfilter_ec_agswitch/{navsim_pred.pkl,picks.npz,apply_stats.json,epdms/}
set -uo pipefail
PHASE=${PHASE:?PHASE=apply|score}
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
NAVSIM_ENV_SH=scripts/navsim/navsim_env.sh
EV=evaluation/grpo_navsim_safe_20261116
ECW=results/navsim_ec_consistency_20261123
W=results/navsim_epdms91_20261130
DUMP=$W/evaldump
MODELS=$W/held/models.pkl
OUT=$W/apply
mkdir -p $OUT
L=$OUT/chain.log
log() { echo "[$(date '+%F %T')] $*" >> $L; }
INFOS=data/infos/navsim_20261019/navsim_navtest.pkl
NH_INFOS=data/infos/navsim_navhard_20261105/navsim_navhard_two_stage.pkl
heads_of() { case $1 in 0) echo results/navsim_safety_scorer_safe_20261117;; 1) echo results/navsim_safety_scorer_safe_s1_20261117;; 2) echo results/navsim_safety_scorer_safe_s2_20261118;; esac; }
rule_of() { local H=$(heads_of $1); [ -f $H/rule_chosen.json ] && echo $H/rule_chosen.json || echo $H/rule_applied.json; }
olddump_of() { [ $2 = 2 ] && echo results/navsim_safety_filter_apply_s2_20261118/${1}_s2_dump || echo results/navsim_safety_filter_apply_20261117/${1}_s$2_dump; }
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=""
apply_job() {  # $1 seed $2 split
  local s=$1 sp=$2 evd ecd new infos mp ans
  if [ $sp = navtest ]; then evd=$EV/full_s$s; ecd=$EV/full_s${s}_safetyfilter_ec; new=$EV/full_s${s}_safetyfilter_ec_agswitch; infos=$INFOS; mp=navtest
  else evd=$EV/full_s${s}_navhard; ecd=$EV/full_s${s}_navhard_safetyfilter_ec; new=$EV/full_s${s}_navhard_safetyfilter_ec_agswitch; infos=$NH_INFOS; mp=navhard; fi
  ans=$W/lang_eval/teacher_ans_$sp.npz
  [ -f $new/apply_stats.json ] && { log "이미 적용: $sp s$s"; return 0; }
  rm -f $new/navsim_pred.pkl $new/picks.npz; rmdir $new 2>/dev/null
  ( source $NAVSIM_ENV_SH && nice -n 10 $NAVSIM_PY tools/navsim/epdms91/apply_ag_split.py --modes-dir $DUMP/${sp}_s$s --old-dump $(olddump_of $sp $s) \
      --ref-pred $evd/navsim_pred.pkl --ec-dir $ecd --heads $(heads_of $s)/heads_x/heads.pt --rule-json $(rule_of $s) \
      --ec-chosen $ECW/select_s0/chosen.json --ec-learned $ECW/select_s0/learned_head.pkl --models $MODELS --lang-ans $ans \
      --infos $infos --seed $s --mapping $mp --out-dir $new ) >> $OUT/${sp}_s${s}_apply.log 2>&1 || { log "실패: $sp s$s 적용"; return 1; }
  log "적용 완료: $sp s$s → $new"
}
score_job() {
  local s=$1 sp=$2 new
  if [ $sp = navtest ]; then new=$EV/full_s${s}_safetyfilter_ec_agswitch; else new=$EV/full_s${s}_navhard_safetyfilter_ec_agswitch; fi
  [ -f $new/apply_stats.json ] || { log "적용 안 됨: $sp s$s"; return 1; }
  [ -d $new/epdms ] && { log "이미 채점 폴더 있음(재채점 안 함): $sp s$s"; return 1; }
  if [ $sp = navtest ]; then
    ( source $NAVSIM_ENV_SH && THREADS=6 nice -n 10 bash tools/navsim/run_navsim_eval_cpu8.sh $new/navsim_pred.pkl $new/epdms $INFOS ) >> $OUT/${sp}_s${s}_score.log 2>&1
  else
    THREADS=6 nice -n 10 bash scripts/navsim/run_navhard_eval_cpu8.sh $new/navsim_pred.pkl $new/epdms $NH_INFOS >> $OUT/${sp}_s${s}_score.log 2>&1
  fi || { log "실패: $sp s$s 채점"; return 1; }
  log "채점 완료: $sp s$s → $new/epdms"
}
R=0
if [ $PHASE = apply ]; then
  grep -q EVALDUMP_ALL_DONE $DUMP/run.log || { log "덤프 미완료"; exit 1; }
  for s in 0 1 2; do for sp in navtest navhard; do apply_job $s $sp || R=1; done; done
  [ $R = 0 ] && echo EPDMS91_APPLY_DONE >> $L || { echo EPDMS91_APPLY_FAILED >> $L; exit 1; }
elif [ $PHASE = score ]; then
  [ "${EPDMS91_SCORE_APPROVED:-0}" = 1 ] || { echo "독립 검토 2 회 통과 전 — EPDMS91_SCORE_APPROVED=1 로만"; exit 1; }
  # 순차(한 번에 하나, 6 스레드 ≤ 16)
  for s in 0 1 2; do for sp in navtest navhard; do score_job $s $sp || R=1; done; done
  if [ $R = 0 ]; then
    ( source $NAVSIM_ENV_SH && $NAVSIM_PY tools/navsim/epdms91/compare_ag.py --ev $EV --seeds 0 1 2 --out $OUT/compare.json ) >> $OUT/compare.log 2>&1 || R=1
  fi
  [ $R = 0 ] && echo EPDMS91_SCORE_DONE >> $L || { echo EPDMS91_SCORE_FAILED >> $L; exit 1; }
fi
