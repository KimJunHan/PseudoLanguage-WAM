#!/bin/bash
# 신규(2026-11-23): EC 일관성 선택의 navtest·navhard 적용(시드 0·1·2) — **사용자 승인 뒤에만** 실행(EC_APPLY_APPROVED=1 필요). 미기동.
#   GPU 불필요: 기존 안전 필터 적용 덤프(modes.npz, 기준 pkl 과 비트 일치 검증 끝)를 그대로 쓴다. CPU 만(적용 ≈ 1–2 분/분할, 채점 스레드 6).
#   ① apply_ec_split.py(그 시드의 안전 헤드·규칙 + navtrain tune 에서 고정한 chosen.json·learned_head.pkl, 선택 없음)
#     → evaluation/grpo_navsim_safe_20261116/full_s{s}[_navhard]_safetyfilter_ec/navsim_pred.pkl
#   ② 체인과 같은 공식 채점 스크립트(navtest: tools/navsim/run_navsim_eval_cpu8.sh, navhard: scripts/navsim/run_navhard_eval_cpu8.sh)
#   ③ 정합 검사(compare_csv.py): 자기·직전 선택이 안전 필터와 같은 token 은 공식 CSV 의 점수가 기존 안전 필터 CSV 와 같아야 한다.
#   순서: 시드 0 → 1 → 2 순차(navtest 다음 navhard). 예상 CPU 시간 ≈ navtest 채점 8–10 분 + navhard 15 분 /시드.
set -uo pipefail
[ "${EC_APPLY_APPROVED:-0}" = 1 ] || { echo "사용자 승인 전 — EC_APPLY_APPROVED=1 로만 실행"; exit 1; }
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
NAVSIM_ENV_SH=scripts/navsim/navsim_env.sh
EV=evaluation/grpo_navsim_safe_20261116
W=results/navsim_ec_consistency_20261123
SEL=${SEL:-$W/select_s0}
OUT=$W/apply
mkdir -p $OUT
L=$OUT/chain.log
log() { echo "[$(date '+%F %T')] $*" >> $L; }
INFOS=data/infos/navsim_20261019/navsim_navtest.pkl
NH_INFOS=data/infos/navsim_navhard_20261105/navsim_navhard_two_stage.pkl
heads_of() { case $1 in 0) echo results/navsim_safety_scorer_safe_20261117;; 1) echo results/navsim_safety_scorer_safe_s1_20261117;; 2) echo results/navsim_safety_scorer_safe_s2_20261118;; esac; }
rule_of() { local H=$(heads_of $1); [ -f $H/rule_chosen.json ] && echo $H/rule_chosen.json || echo $H/rule_applied.json; }
dump_of() { [ $2 = 2 ] && echo results/navsim_safety_filter_apply_s2_20261118/${1}_s2_dump || echo results/navsim_safety_filter_apply_20261117/${1}_s$2_dump; }
for f in $SEL/chosen.json $SEL/learned_head.pkl; do [ -f $f ] || { log "없음: $f"; echo EC_APPLY_FAILED >> $L; exit 1; }; done
job() {  # $1 seed $2 split
  local s=$1 sp=$2 evd fil new infos mp
  if [ $sp = navtest ]; then evd=$EV/full_s$s; fil=$EV/full_s${s}_safetyfilter; new=$EV/full_s${s}_safetyfilter_ec; infos=$INFOS; mp=navtest
  else evd=$EV/full_s${s}_navhard; fil=$EV/full_s${s}_navhard_safetyfilter; new=$EV/full_s${s}_navhard_safetyfilter_ec; infos=$NH_INFOS; mp=navhard; fi
  local H=$(heads_of $s) dump=$(dump_of $sp $s)
  if [ ! -f $new/navsim_pred.pkl ]; then
    ( source $NAVSIM_ENV_SH && $NAVSIM_PY tools/navsim/ec_consistency/apply_ec_split.py --modes-dir $dump --ref-pred $evd/navsim_pred.pkl \
        --filter-pred $fil/navsim_pred.pkl --heads $H/heads_x/heads.pt --rule-json $(rule_of $s) --chosen $SEL/chosen.json \
        --learned $SEL/learned_head.pkl --infos $infos --mapping $mp --out-dir $new ) >> $OUT/${sp}_s${s}_apply.log 2>&1 || { log "실패: $sp s$s 적용"; return 1; }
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
  ( source $NAVSIM_ENV_SH && $NAVSIM_PY tools/navsim/ec_consistency/compare_csv.py --ev $EV --seeds 0 1 2 --out $OUT/compare.json ) >> $OUT/compare.log 2>&1 || R=1
fi
[ $R = 0 ] && echo EC_APPLY_DONE >> $L || { echo EC_APPLY_FAILED >> $L; exit 1; }
