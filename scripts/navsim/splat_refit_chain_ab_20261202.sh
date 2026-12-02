#!/bin/bash
# 수정(2026-12-02 22시): A/B 갈래판(사전 등록 부록 0d756aec…) — splat_refit_chain_20261202.sh 사본. tune 뒤 select(OOF A/B) → 고른 갈래 fit → judge.
# 원판 머리말: NAVSIM splat 통일 — 안전 헤드 재학습(즉시) → tune 재덤프 6 조각 DONE 대기 → 판정기 재적합 → held2 자료 대기 → held2 1 회 판정.
#   사전 등록 docs/splat_unify_navsim_prereg_20261202.md(sha256 c7d13d42…). CPU 만(CUDA_VISIBLE_DEVICES=""). 실패 = 멈춤(재시도·건너뛰기 없음). STOP 파일 = 멈춤.
#   navtest·navhard 적용은 이 체인 밖(판정 뒤 별도 사본).
set -u
R=/home1/irteam/data-vol1/src/HiP-AD_refactor
O=$R/results/splat_unify_20261202/navsim_refit
mkdir -p $O
if [ "${RUN_COPY:-0}" != 1 ]; then
    cp_=$O/chain_ab.$(date +%m%d_%H%M%S).sh; cp "$(readlink -f "$0")" "$cp_"; RUN_COPY=1 exec bash "$cp_" "$@"
fi
exec 8>"$O/.chain_ab.lock"; flock -n 8 || { echo "이미 실행 중"; exit 1; }
source /home1/irteam/data-vol1/hipad_env.sh > /dev/null 2>&1
cd $R
export CUDA_VISIBLE_DEVICES="" PYTHONPATH=. OMP_NUM_THREADS=12 MKL_NUM_THREADS=12
RD=$R/results/splat_unify_20261202/navsim_dump
log() { echo "[$(date '+%F %T')] [NAVSIM splat 재적합 A/B] $*" | tee -a $O/chain.log; }
stopchk() { [ -f $O/STOP ] && { log "STOP → 중지"; exit 3; }; return 0; }
want=$(cat $R/results/splat_unify_20261202/navsim_prereg.sha256 | cut -d' ' -f1)
got=$(sha256sum $R/docs/splat_unify_navsim_prereg_20261202.md | cut -d' ' -f1)
[ "$want" = "$got" ] || { log "사전 등록 해시 불일치 → 중지"; exit 2; }
wa=$(cut -d' ' -f1 $R/results/splat_unify_20261202/navsim_prereg_addendum_ab.sha256); ga=$(sha256sum $R/docs/splat_unify_navsim_prereg_20261202_addendum_ab.md | cut -d' ' -f1)
[ "$wa" = "$ga" ] || { log "부록 해시 불일치 → 중지"; exit 2; }
log "=== 시작 ==="
for s in 0 1 2; do
  stopchk
  [ -f $O/heads_s$s/heads.pt ] || { log "헤드 s$s 학습 시작"; nice -n 10 python tools/splat_unify/navsim_refit.py heads --seed $s >> $O/heads_s$s.log 2>&1 || { log "헤드 s$s 실패 → 중지"; exit 4; }; log "헤드 s$s 끝"; }
done
log "tune 재덤프 6 조각 DONE 대기"
until [ $(ls $RD/tune_s{0,1,2}_{a,b}/DONE 2>/dev/null | wc -l) -eq 6 ]; do stopchk; sleep 300; done
[ -f $O/ab_select.json ] || { log "A/B 고르기(tune OOF) 시작"; nice -n 10 python tools/splat_unify/navsim_refit_ab.py select >> $O/ab_select.log 2>&1 || { log "select 실패 → 중지"; exit 5; }; }
log "고른 갈래: $(grep '^\[select\] Δ' $O/ab_select.log | tail -1)"
[ -f $O/models.pkl ] || { log "판정기 재적합 시작"; nice -n 10 python tools/splat_unify/navsim_refit_ab.py fit >> $O/fit.log 2>&1 || { log "fit 실패 → 중지"; exit 5; }; log "판정기 재적합 끝"; }
log "held2 자료 대기(재덤프 6 조각 + 교사 재선택 체인 held2 채점·특징)"
until python - <<'PY' 2>/dev/null
import sys; sys.path.insert(0, "tools/splat_unify"); import navsim_refit as N; sys.exit(1 if N.held2_ready() else 0)
PY
do stopchk; sleep 300; done
[ -f $O/judge.json ] || { log "held2 판정 시작(1 회)"; nice -n 5 python tools/splat_unify/navsim_refit_ab.py judge >> $O/judge.log 2>&1 || { log "judge 실패 → 중지"; exit 6; }; }
log "판정 끝: $(grep '^\[판정\]' $O/judge.log | tail -1)"
echo DONE >> $O/chain.log
