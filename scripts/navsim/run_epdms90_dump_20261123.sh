#!/bin/bash
# 신규(2026-11-23): navtest EPDMS ≥ 90 작업 — navtrain 사슬 창 추가 덤프(추론 전용, GPU0 공용, 결정적 평가 경로).
#   chains_ext.npz 순서 = [tune 새 token N_NEW | 기존 tune 9,002 | 기존 held 9,005].
#   1단계: 시드 0 tune 새 token(2 샤드) + 시드 1·2 held(각 1 샤드) 동시 → 2단계: 시드 1·2 tune 전체(각 2 샤드).
#   GPU0 은 공용: 샤드마다 --max-gpu-gb 18 로 상한, 1단계 4 샤드·2단계 4 샤드(합 ≤ 72 GB, nuScenes 대기 작업 25 GB 와 공존).
#   실행은 사본으로(실행 중 편집 금지). 로그는 >> 로 덧붙인다.
set -uo pipefail
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1
export HIPAD_DAF_DETERMINISTIC=1 CUDA_VISIBLE_DEVICES=0 HIPAD_ALLOW_GPU0=1
W=results/navsim_epdms90_20261123
CH=$W/chains_ext.npz
CFG=configs/navsim/v2_teacher/stage2/test_e3_nuim_gtfilt_vz0_b32.py
CK() { echo results/grpo_navsim_safe_20261116/runs/full_s$1/final_ema.pth; }
L=$W/dump_chain.log
log() { echo "[$(date '+%F %T')] $*" >> $L; }
read NNEW NTUNE NALL < <(python -c "
import json,numpy as np; m=json.load(open('$W/chains_ext.json')); z=np.load('$CH')
assert (z['split'][:m['n_tune_new']+m['n_tune_old']]=='tune').all() and (z['split'][m['n_tune_new']+m['n_tune_old']:]=='held').all()
print(m['n_tune_new'], m['n_tune_new']+m['n_tune_old'], m['n'])")
log "시작 NNEW=$NNEW NTUNE=$NTUNE NALL=$NALL"
dump() {  # seed out start count
  python tools/navsim/ec_consistency/dump_chain_windows.py $CFG $(CK $1) --chains $CH --out $W/dump/$2 --start $3 --count $4 \
    --workers 5 --max-gpu-gb 18 >> $W/dump/$2.log 2>&1
}
mkdir -p $W/dump
H=$((NNEW / 2))
dump 0 s0_tunenew_a 0 $H & P1=$!
dump 0 s0_tunenew_b $H $((NNEW - H)) & P2=$!
dump 1 s1_held $NTUNE $((NALL - NTUNE)) & P3=$!
dump 2 s2_held $NTUNE $((NALL - NTUNE)) & P4=$!
RC=0
for p in $P1 $P2 $P3 $P4; do wait $p || RC=1; done
log "1단계 종료 rc=$RC"
[ $RC = 0 ] || { echo DUMP_STAGE1_FAILED >> $L; exit 1; }
echo DUMP_STAGE1_DONE >> $L
T2=$((NTUNE / 2))
dump 1 s1_tune_a 0 $T2 & P1=$!
dump 1 s1_tune_b $T2 $((NTUNE - T2)) & P2=$!
dump 2 s2_tune_a 0 $T2 & P3=$!
dump 2 s2_tune_b $T2 $((NTUNE - T2)) & P4=$!
RC=0
for p in $P1 $P2 $P3 $P4; do wait $p || RC=1; done
log "2단계 종료 rc=$RC"
[ $RC = 0 ] && echo DUMP_STAGE2_DONE >> $L || { echo DUMP_STAGE2_FAILED >> $L; exit 1; }
