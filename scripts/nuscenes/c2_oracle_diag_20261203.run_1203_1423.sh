#!/bin/bash
# 신규(2026-12-03, 진단 "2번"): C2-T 오라클 매개변수 치환 진단 — docs/c2_map_prereg_20261203.md §6. 실행은 사본으로. 관문 아님.
#   ① OR1..OR5 렌더 fit·held(CPU, 동시 5) ② 예측기 OR1..OR5 시드 0(GPU 2/3/0 여유 선택, 동시 ≤ 2, GPU1 금지) ③ F0 의 T_s0·O_s0 가 생기면 표.
source /home1/irteam/data-vol1/hipad_env.sh || exit 1
cd /home1/irteam/data-vol1/src/HiP-AD_refactor || exit 1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
R=results/c2_temporal_20261203; FD=$R/feats; OD=$R/oracle; mkdir -p $OD
exec 8>"$OD/.lock"; flock -n 8 || { echo "이미 실행 중"; exit 1; }
LOG=$OD/run.log; L() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $LOG; }
NEED=${NEED:-26}; MARGIN=${MARGIN:-10}
free_gb() { nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits -i $1 | awk -F, '{printf "%d", ($1-$2)/1024}'; }
pick_gpu() { for g in 2 3 0; do [ "$(free_gb $g)" -ge $(( NEED + MARGIN )) ] && { echo $g; return; }; done; }
envfor() { [ "$1" = 0 ] && echo "HIPAD_ALLOW_GPU0=1 CUDA_VISIBLE_DEVICES=0" || echo "CUDA_VISIBLE_DEVICES=$1"; }
L "시작 pid $$"
for sp in fit held; do
    P=(); for v in OR1 OR2 OR3 OR4 OR5; do
        [ -f $FD/${sp}_render_$v.npy ] && continue
        python tools/c2_temporal/oracle.py $FD $sp $v > $OD/render_${sp}_$v.log 2>&1 & P+=($!)
    done
    for p in "${P[@]}"; do wait $p || { L "렌더 $sp 실패 → 중단"; exit 1; }; done
    L "렌더 $sp 끝"
done
declare -A PIDS
for v in OR1 OR2 OR3 OR4 OR5; do
    [ -f $OD/${v}_s0/held_err.npz ] && continue
    while :; do
        [ -f $OD/STOP ] && { L "STOP"; exit 3; }
        for p in "${!PIDS[@]}"; do kill -0 $p 2>/dev/null || { wait $p || { L "${PIDS[$p]} 실패 → 중단"; wait; exit 1; }; unset PIDS[$p]; }; done
        if [ ${#PIDS[@]} -lt 2 ]; then g=$(pick_gpu); [ -n "$g" ] && break; fi
        sleep 90
    done
    L "예측기 $v s0 GPU$g"
    env $(envfor $g) python tools/c2_temporal/fpred_oracle.py $FD $v 0 $OD > $OD/fpred_$v.log 2>&1 &
    PIDS[$!]=$v; sleep 240
done
for p in "${!PIDS[@]}"; do wait $p || { L "${PIDS[$p]} 실패 → 중단"; exit 1; }; done
until [ -f $R/f0/T_s0/held_err.npz ] && [ -f $R/f0/O_s0/held_err.npz ]; do sleep 120; done
python tools/c2_temporal/oracle_table.py $R/f0 $OD >> $LOG 2>&1 || { L "표 실패"; exit 1; }
L "오라클 표 끝 → $OD/oracle_table.json"
