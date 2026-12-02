#!/bin/bash
# 수정(2026-11-30 23:2x): 새 파일. dn_final_chain_20261127.run_1127_2035.sh 의 갈래 마무리 버그 대응.
#   원인: 시드 하위 셸 pid 를 ( ... ) & 안의 다른 하위 셸에서 wait → "not a child of this shell" → rc=1 → FAILED_lang 오표시.
#   시드 하위 셸(478878·484658·487451)은 고아가 되어 정상 진행 중. 이 스크립트는 그들이 끝나길 kill -0 로 기다린 뒤
#   시드 기록의 "최종 평가 완료" 로 성공을 확인하고, 원 체인의 summary() 와 같은 요약을 만든다. 재학습·재평가 없음(val 추가 사용 없음).
#   MeanFlow 대기기가 그 사이 GPU3/0 을 잡지 않도록 claims/gpu{3,0}.$$ 를 둔다(원 체인 의미 유지).
set -u
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
R=results/nusc_dn_final_20261127; LOG=$R/run.log
PY=/home1/irteam/data-vol1/anaconda3/envs/hipad_bw/bin/python
PIDS="478878 484658 487451"; SEEDS="0 1 2"; S3=hipad_nusc_dnfinal_lang_stage3_sft_mcmc; TAG=lang
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
touch $R/claims/gpu3.$$ $R/claims/gpu0.$$
trap 'rm -f $R/claims/gpu3.$$ $R/claims/gpu0.$$' EXIT
log "[마무리] 체인 wait 버그로 FAILED_lang 오표시 — 시드 하위 셸($PIDS) 끝날 때까지 기다림(scripts/nuscenes/dn_final_finish_lang_20261130.sh, pid $$)"
while :; do a=0; for p in $PIDS; do kill -0 $p 2>/dev/null && a=1; done; [ $a = 0 ] && break; sleep 120; done
ok=1; for s in $SEEDS; do grep -q "시드 $s 최종 평가 완료" $R/${TAG}_seed$s.log || { ok=0; log "[마무리] 시드 $s 미완료 — $R/${TAG}_seed$s.log 확인 필요"; }; done
[ $ok = 1 ] || { log "[마무리] 실패한 시드가 있다"; exit 1; }
mv $R/FAILED_lang $R/FAILED_lang.wait_bug_false_alarm 2>/dev/null
SUM=results/${S3}_3seed_det_sel_summary.txt
# 원 체인 summary() 의 파이썬 부분을 그대로 꺼내 실행(같은 계산)
sed -n '/^summary() {/,/^}/p' scripts/nuscenes/dn_final_chain_20261127.run_1127_2035.sh | sed -n "/<<'PYEOF'/,/^PYEOF/p" | sed '1d;$d' > $R/summary_lang.py
$PY $R/summary_lang.py "$S3" "$SEEDS" "$TAG" > "$SUM" || { log "[마무리] 요약 실패"; exit 1; }
cat "$SUM" | tee -a "$LOG"
log "=== 갈래 lang 완료 (마무리 스크립트) ==="
