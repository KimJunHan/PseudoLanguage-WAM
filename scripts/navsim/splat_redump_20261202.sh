#!/bin/bash
# 신규(2026-12-02): 사용자 승인(12-02 18:4x "권장안대로") — NAVSIM splat 통일 재덤프(docs/splat_unify_20261202.md §4).
#   도구 = tools/splat_unify/navsim_dump/*_splatp.py (기존 epdms92 덤프 도구 사본 + 공유 splat 점유 splatP16 기록; box 추론·기준 비트 단언 그대로).
#   작업(배포 GRPO 3 시드 safe_20261116): tune(chains_ext [0, NTUNE) 2 조각) → held2(chains_held2 전부 2 조각) → navtest → navhard.
#   GPU3 만(NAVSIM 전용, GPU1 절대 금지). 작업 하나 시작 조건: GPU3 여유 ≥ 20 GB. 동시 SLOTS 개. 진행 중 NAVSIM 교사 재선택 체인은 건드리지 않음.
#   실행은 사본(results/splat_unify_20261202/navsim_dump/run.<시각>.sh), flock, STOP 파일이면 중지, 실패 = 멈춤(재시도·건너뛰기 없음; 끝난 덩어리는 이어짐).
set -u
R=/home1/irteam/data-vol1/src/HiP-AD_refactor
cd $R
W=$R/results/splat_unify_20261202/navsim_dump
mkdir -p $W
if [ "${RUN_COPY:-0}" != 1 ]; then
    cp_=$W/run.$(date +%m%d_%H%M%S).sh; cp "$(readlink -f "$0")" "$cp_"; RUN_COPY=1 exec bash "$cp_" "$@"
fi
exec 7>"$W/.run.lock"; flock -n 7 || { echo "이미 실행 중"; exit 1; }
source /home1/irteam/data-vol1/hipad_env.sh > /dev/null 2>&1
cd $R
export HIPAD_DAF_DETERMINISTIC=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=3 HEADROOM_ALLOW_GPU=3 PYTHONPATH=. OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
unset HIPAD_ALLOW_GPU0
CFG=configs/navsim/v2_teacher/stage2/test_e3_nuim_gtfilt_vz0_b32.py
EV=evaluation/grpo_navsim_safe_20261116
CK() { echo results/grpo_navsim_safe_20261116/runs/full_s$1/final_ema.pth; }
CH=results/navsim_epdms90_20261123/chains_ext.npz
CH2=results/navsim_teacher_rerank_20261202/chains_held2.npz
T=tools/splat_unify/navsim_dump
SLOTS=${SLOTS:-6}; NEED_GB=20
log() { echo "[$(date '+%F %T')] [NAVSIM splat 재덤프] $*" | tee -a $W/run.log; }
PGS=""
kill_all() { for g in $PGS; do kill -TERM -- -$g 2>/dev/null; done; sleep 10; for g in $PGS; do kill -KILL -- -$g 2>/dev/null; done; }
guard() { [ -f $W/STOP ] && { log "STOP → 중지"; kill_all; echo STOPPED >> $W/run.log; exit 3; }; return 0; }
free_gb() { echo $(( $(nvidia-smi -i 3 --query-gpu=memory.free --format=csv,noheader,nounits | head -1) / 1024 )); }
read NTUNE < <(python -c "
import json,numpy as np; m=json.load(open('results/navsim_epdms90_20261123/chains_ext.json')); z=np.load('$CH')
nt=m['n_tune_new']+m['n_tune_old']; assert (z['split'][:nt]=='tune').all() and (z['split'][nt:]=='held').all(); print(nt)")
NH2=$(python -c "import numpy as np; print(len(np.load('$CH2')['tokens']))")
HT=$((NTUNE / 2)); HH=$((NH2 / 2))
log "=== 시작: NTUNE=$NTUNE NH2=$NH2 SLOTS=$SLOTS ==="
J=()
for s in 0 1 2; do
  J+=("tune_s${s}_a|python $T/dump_chain_windows_agent_splatp.py $CFG $(CK $s) --chains $CH --out $W/tune_s${s}_a --start 0 --count $HT --workers 3 --max-gpu-gb 3")
  J+=("tune_s${s}_b|python $T/dump_chain_windows_agent_splatp.py $CFG $(CK $s) --chains $CH --out $W/tune_s${s}_b --start $HT --count $((NTUNE - HT)) --workers 3 --max-gpu-gb 3")
done
for s in 0 1 2; do
  J+=("held2_s${s}_a|python $T/dump_chain_windows_agent_splatp.py $CFG $(CK $s) --chains $CH2 --out $W/held2_s${s}_a --start 0 --count $HH --workers 3 --max-gpu-gb 3")
  J+=("held2_s${s}_b|python $T/dump_chain_windows_agent_splatp.py $CFG $(CK $s) --chains $CH2 --out $W/held2_s${s}_b --start $HH --count $((NH2 - HH)) --workers 3 --max-gpu-gb 3")
done
for s in 0 1 2; do
  J+=("navtest_s$s|python $T/dump_eval_split_agent_splatp.py $CFG $(CK $s) --ref-pred $EV/full_s$s/navsim_pred.pkl --out $W/navtest_s$s --workers 3")
  J+=("navhard_s$s|python $T/dump_eval_split_agent_splatp.py $EV/full_s${s}_navhard/navhard_test_cfg.py $(CK $s) --ref-pred $EV/full_s${s}_navhard/navsim_pred.pkl --out $W/navhard_s$s --workers 3")
done
declare -A P=(); i=0; rc=0
while [ $i -lt ${#J[@]} ] || [ ${#P[@]} -gt 0 ]; do
  guard
  if [ $i -lt ${#J[@]} ] && [ ${#P[@]} -lt $SLOTS ]; then
    name=${J[$i]%%|*}; cmd=${J[$i]#*|}
    if [ -f $W/$name/DONE ]; then log "$name 이미 끝남"; i=$((i + 1)); continue; fi
    f=$(free_gb)
    if [ "$f" -ge $NEED_GB ]; then
      setsid bash -c "$cmd" >> $W/$name.log 2>&1 < /dev/null &
      pid=$!; P[$pid]=$name; PGS="$PGS $pid"; i=$((i + 1)); log "$name 시작(PGID $pid, GPU3 여유 ${f} GB)"; sleep 90; continue
    fi
  fi
  sleep 60
  for pid in "${!P[@]}"; do
    if ! kill -0 $pid 2>/dev/null; then
      wait $pid; r=$?; name=${P[$pid]}; unset "P[$pid]"
      if [ $r = 0 ] && [ -f $W/$name/DONE ]; then log "$name 끝"; else log "$name 실패 rc=$r → 중지"; rc=1; fi
    fi
  done
  [ $rc != 0 ] && { kill_all; echo FAILED >> $W/run.log; exit 1; }
done
echo ALL_DONE >> $W/run.log
log "=== 전부 끝 ==="
