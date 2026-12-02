#!/bin/bash
# 신규(2026-12-02): NAVSIM 교사 재선택 머리 이식 체인(docs/navsim_teacher_rerank_20261202.md). 원본 — 실행은 results/... 사본으로.
#   1) prep A(tune·navtest·navhard) 대기 → select 9(GPU3) → 스택 판정기 재학습 G/S/O(CPU)
#   2) held2: 남은 창 덤프 시드별 4 조각 DONE 대기 → 조립 → 후보 채점 → 지도·에이전트 특징 → prep
#   3) final 9(GPU3) → 사전 등록 해시 확인 → judge 1 회(held2). STOP 파일이면 중지, 실패하면 멈춤(재시도·건너뛰기 없음).
set -u
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1
W=results/navsim_teacher_rerank_20261202; LOG=$W/run.log; REST=results/navsim_action_head_20261202/navtrain_dump
exec 8>$W/.chain.lock; flock -n 8 || { echo "이미 실행 중"; exit 1; }
export PYTHONPATH=. OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
log() { echo "[$(date '+%F %T')] $*" >> $LOG; }
stop() { [ -f $W/STOP ] && { log STOP; exit 3; }; }
gpu_ok() { local f c; f=$(nvidia-smi -i 3 --query-gpu=memory.free --format=csv,noheader,nounits | head -1); c=$(nvidia-smi -i 3 | grep -c CarlaUE4); [ "$f" -ge 30720 ] && [ "$c" = 0 ]; }
gpu_run() { until gpu_ok; do stop; log "GPU3 여유 < 30 GB → 5 분 뒤"; sleep 300; done
  CUDA_VISIBLE_DEVICES=3 RERANK_ALLOW_GPU=3 nice -n 5 python tools/navsim_teacher_rerank/head.py "$@" >> $W/head_$1_s$2_$3.log 2>&1; }

# ---- 1) select
until grep -q PREP_A_DONE $LOG 2>/dev/null; do stop; sleep 120; done
for s in 0 1 2; do for arm in G S O; do
  stop; [ -f $W/choice_s${s}_${arm}.json ] && continue
  log "select s$s $arm 시작"; gpu_run select $s $arm || { log "select s$s $arm 실패"; exit 6; }; log "select s$s $arm 끝"
done; done
log SELECT_DONE
for arm in G S O; do
  [ -f $W/stack_models_${arm}.pkl ] || ( CUDA_VISIBLE_DEVICES="" nice -n 10 python tools/navsim_teacher_rerank/stack.py fit $arm >> $W/stack_fit_${arm}.log 2>&1 || echo FAIL >> $W/stack_fit_${arm}.log ) &
done

# ---- 2) held2
for s in 0 1 2; do
  until [ $(ls $REST/s${s}_r?/DONE 2>/dev/null | wc -l) = 4 ]; do stop; sleep 300; done
  [ -f $W/held2/s$s/DONE ] || { CUDA_VISIBLE_DEVICES="" python tools/navsim_teacher_rerank/newheld.py assemble --seed $s >> $W/held2_s$s.log 2>&1 || { log "assemble s$s 실패"; exit 6; }; }
  if [ ! -f $W/held2/s$s/score/scores.npz ]; then
    log "held2 s$s 채점 시작"
    ( source scripts/navsim/navsim_env.sh >/dev/null 2>&1; nice -n 10 $NAVSIM_PY tools/navsim/ec_consistency/score_chain_states.py --modes $W/held2/s$s/modes.npz --out $W/held2/s$s/score --workers 12 ) >> $W/held2_s$s.score.log 2>&1 || { log "held2 s$s 채점 실패"; exit 6; }
  fi
  CUDA_VISIBLE_DEVICES="" nice -n 10 python -c "
import sys; sys.path[:0]=['tools/navsim/epdms92','tools/navsim/epdms91']
import mapfeat92 as MF, agfeat as AG, os
d='$W/held2/s$s'; MF.run_dir(d)
os.path.exists(d+'/agfeat.npz') or AG.compute_dir(d)" >> $W/held2_s$s.log 2>&1 || { log "held2 s$s 특징 실패"; exit 6; }
  [ -f $W/prep_s${s}_held2.npz ] || { CUDA_VISIBLE_DEVICES="" nice -n 10 python tools/navsim_teacher_rerank/prep.py --seed $s --split held2 >> $W/prep_s${s}_held2.log 2>&1 || { log "prep held2 s$s 실패"; exit 6; }; }
  log "held2 s$s 준비 끝"
done
wait
for arm in G S O; do grep -q FAIL $W/stack_fit_${arm}.log 2>/dev/null && { log "stack fit $arm 실패"; exit 6; }; [ -f $W/stack_models_${arm}.pkl ] || { log "stack fit $arm 없음"; exit 6; }; done
log FIT_HELD2_DONE

# ---- 3) final → judge
for s in 0 1 2; do for arm in G S O; do
  stop; [ -f $W/final_s${s}_${arm}.npz ] && continue
  gpu_run final $s $arm || { log "final s$s $arm 실패"; exit 6; }; log "final s$s $arm 끝"
done; done
h=$(sha256sum docs/navsim_teacher_rerank_20261202.md | cut -d' ' -f1)
[ "$h" = "$(cut -d' ' -f1 $W/prereg.sha256)" ] || { log "사전 등록 해시 불일치 — judge 안 함"; exit 7; }
CUDA_VISIBLE_DEVICES="" nice -n 5 python tools/navsim_teacher_rerank/stack.py judge >> $W/judge.log 2>&1 || { log "judge 실패"; exit 6; }
log JUDGE_DONE
