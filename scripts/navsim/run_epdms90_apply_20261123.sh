#!/bin/bash
# 신규(2026-11-23): navtest EPDMS ≥ 90 작업 — 교체 판정기의 navtest·navhard 적용(시드 0·1·2).
#   **사용자 승인 뒤에만** 실행(EPDMS90_APPLY_APPROVED=1 필요). 독립 검토 2회 전에는 띄우지 않는다. 실행은 사본으로.
#   GPU 불필요: 기존 안전 필터 적용 덤프(modes.npz, 기준 pkl 과 비트 일치 검증 끝)와 기존 EC 선택 적용 결과(picks.npz·pred)를 그대로 쓴다.
#   ① apply_switch_split.py: 그 시드의 안전 헤드·규칙 A + EC 선택(chosen.json·learned_head.pkl, 기존과 같음) + 교체 판정기
#      (results/navsim_epdms90_20261123/final/switch_s{s}.pkl, chosen_switch.json — navtrain tune 에서만 고정). 선택·튜닝 없음.
#      단언: 교체를 끈 순차 선택 = 기존 EC 선택 적용 결과(token 마다), 같은 후보면 pred 비트 동일.
#      → evaluation/grpo_navsim_safe_20261116/full_s{s}[_navhard]_safetyfilter_ec_switch/navsim_pred.pkl
#   ② 공식 채점(기존 체인과 같은 스크립트: navtest tools/navsim/run_navsim_eval_cpu8.sh, navhard scripts/navsim/run_navhard_eval_cpu8.sh)
#   ③ compare_switch.py: 자기·직전 선택이 기존 EC 선택과 같은 token 은 공식 CSV 점수가 같아야 함(정합), 3 시드 평균 로그 부트스트랩.
#   예상 CPU 시간: 적용 ≈ 2–4 분/분할 + 채점 navtest ≈ 10 분·navhard ≈ 18 분 → 6 작업 ≈ 1.5 h.
set -uo pipefail
[ "${EPDMS90_APPLY_APPROVED:-0}" = 1 ] || { echo "사용자 승인 전 — EPDMS90_APPLY_APPROVED=1 로만 실행"; exit 1; }
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
NAVSIM_ENV_SH=scripts/navsim/navsim_env.sh
EV=evaluation/grpo_navsim_safe_20261116
ECW=results/navsim_ec_consistency_20261123
W=results/navsim_epdms90_20261123
FIN=${FIN:-$W/final}
OUT=$W/apply
mkdir -p $OUT
L=$OUT/chain.log
log() { echo "[$(date '+%F %T')] $*" >> $L; }
INFOS=data/infos/navsim_20261019/navsim_navtest.pkl
NH_INFOS=data/infos/navsim_navhard_20261105/navsim_navhard_two_stage.pkl
heads_of() { case $1 in 0) echo results/navsim_safety_scorer_safe_20261117;; 1) echo results/navsim_safety_scorer_safe_s1_20261117;; 2) echo results/navsim_safety_scorer_safe_s2_20261118;; esac; }
rule_of() { local H=$(heads_of $1); [ -f $H/rule_chosen.json ] && echo $H/rule_chosen.json || echo $H/rule_applied.json; }
dump_of() { [ $2 = 2 ] && echo results/navsim_safety_filter_apply_s2_20261118/${1}_s2_dump || echo results/navsim_safety_filter_apply_20261117/${1}_s$2_dump; }
for f in $ECW/select_s0/chosen.json $ECW/select_s0/learned_head.pkl $FIN/chosen_switch.json $FIN/switch_s0.pkl $FIN/switch_s1.pkl $FIN/switch_s2.pkl; do
  [ -f $f ] || { log "없음: $f"; echo EPDMS90_APPLY_FAILED >> $L; exit 1; }
done
job() {  # $1 seed $2 split
  local s=$1 sp=$2 evd ecd new infos mp
  if [ $sp = navtest ]; then evd=$EV/full_s$s; ecd=$EV/full_s${s}_safetyfilter_ec; new=$EV/full_s${s}_safetyfilter_ec_switch; infos=$INFOS; mp=navtest
  else evd=$EV/full_s${s}_navhard; ecd=$EV/full_s${s}_navhard_safetyfilter_ec; new=$EV/full_s${s}_navhard_safetyfilter_ec_switch; infos=$NH_INFOS; mp=navhard; fi
  local H=$(heads_of $s) dump=$(dump_of $sp $s)
  # 수정(2026-11-24, 검토 A): 적용 완료 판정은 apply_stats.json(마지막에 씀) 기준 — pred 만 쓰고 죽은 경우 재적용
  if [ ! -f $new/apply_stats.json ]; then rm -f $new/navsim_pred.pkl $new/picks.npz; rmdir $new 2>/dev/null; fi
  if [ ! -f $new/apply_stats.json ]; then
    ( source $NAVSIM_ENV_SH && $NAVSIM_PY tools/navsim/epdms90/apply_switch_split.py --modes-dir $dump --ref-pred $evd/navsim_pred.pkl \
        --ec-dir $ecd --heads $H/heads_x/heads.pt --rule-json $(rule_of $s) --ec-chosen $ECW/select_s0/chosen.json \
        --ec-learned $ECW/select_s0/learned_head.pkl --switch $FIN/switch_s$s.pkl --switch-chosen $FIN/chosen_switch.json \
        --infos $infos --mapping $mp --out-dir $new ) >> $OUT/${sp}_s${s}_apply.log 2>&1 || { log "실패: $sp s$s 적용"; return 1; }
  fi
  if [ $sp = navtest ]; then
    ( source $NAVSIM_ENV_SH && THREADS=6 bash tools/navsim/run_navsim_eval_cpu8.sh $new/navsim_pred.pkl $new/epdms $INFOS ) >> $OUT/${sp}_s${s}_score.log 2>&1
  else
    THREADS=6 bash scripts/navsim/run_navhard_eval_cpu8.sh $new/navsim_pred.pkl $new/epdms $NH_INFOS >> $OUT/${sp}_s${s}_score.log 2>&1
  fi || { log "실패: $sp s$s 채점"; return 1; }
  log "완료: $sp s$s → $new/epdms"
}
R=0
for s in 0 1 2; do for sp in navtest navhard; do job $s $sp || R=1; done; done
if [ $R = 0 ]; then
  ( source $NAVSIM_ENV_SH && $NAVSIM_PY tools/navsim/epdms90/compare_switch.py --ev $EV --seeds 0 1 2 --old _safetyfilter_ec \
      --new _safetyfilter_ec_switch --pick-old-key ec --out $OUT/compare.json ) >> $OUT/compare.log 2>&1 || R=1
fi
[ $R = 0 ] && echo EPDMS90_APPLY_DONE >> $L || { echo EPDMS90_APPLY_FAILED >> $L; exit 1; }
