#!/bin/bash
# 신규(2026-11-23): EC 일관성 선택 — navtrain 사슬 창 덤프(추론 전용, GPU0, 시드 0 최종 모델). 사용자 허가: GPU0 ≤ 3 h 추론.
#   chains.npz 의 tune 9,002(앞) + held 9,005(뒤) = 18,007 창을 두 샤드로 GPU0 에 동시에. 결정적 평가 경로(HIPAD_DAF_DETERMINISTIC=1).
set -uo pipefail
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1
export HIPAD_DAF_DETERMINISTIC=1 CUDA_VISIBLE_DEVICES=0 HIPAD_ALLOW_GPU0=1
W=results/navsim_ec_consistency_20261123
CFG=configs/navsim/v2_teacher/stage2/test_e3_nuim_gtfilt_vz0_b32.py
CK=results/grpo_navsim_safe_20261116/runs/full_s0/final_ema.pth
L=$W/chain_dump.log
log() { echo "[$(date '+%F %T')] $*" >> $L; }
NT=$(python -c "import numpy as np; z=np.load('$W/chains.npz'); print((z['split']=='tune').sum(), len(z['tokens']))")
set -- $NT; NTUNE=$1; NALL=$2
log "시작 tune=$NTUNE all=$NALL"
python tools/navsim/ec_consistency/dump_chain_windows.py $CFG $CK --chains $W/chains.npz --out $W/tune_s0 --start 0 --count $NTUNE --workers 6 >> $W/tune_s0.dump.log 2>&1 & PA=$!
python tools/navsim/ec_consistency/dump_chain_windows.py $CFG $CK --chains $W/chains.npz --out $W/held_s0 --start $NTUNE --count $((NALL-NTUNE)) --workers 6 >> $W/held_s0.dump.log 2>&1 & PB=$!
wait $PA; RA=$?; wait $PB; RB=$?
log "종료 tune=$RA held=$RB"
if [ $RA = 0 ] && [ -f $W/tune_s0/DONE ] && [ $RB = 0 ] && [ -f $W/held_s0/DONE ]; then echo EC_DUMP_DONE >> $L; else echo EC_DUMP_FAILED >> $L; exit 1; fi
