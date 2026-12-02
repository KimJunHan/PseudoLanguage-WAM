#!/bin/bash
# 신규(2026-12-02 12:5x): 행동 머리 B2D 기록 체인 2판 — train 교사 키프레임 흐름 3 샤드(dump_b2d.py --kf_shard k/3, GPU2) +
#   이미 돌고 있는 val 전 프레임 기록(run_dump_b2d.sh 첫판이 띄운 프로세스, results.pkl 비트 대조)의 끝 대기 → prep_b2d(CPU) → 단위 시험(train 만).
#   첫판(run_dump_b2d.sh)은 train 전 프레임 순차가 CPU 경합으로 ≈ 50–60 h 라 train 만 중지(docs/b2d_action_head_20261202.md §2 등록 이력).
#   끝 표시 'DUMP_PREP_DONE' 은 같은 로그(run_dump.log)에 쓴다 — run_action_b2d.sh 사본이 이것을 기다린다.
#   실행은 사본으로. STOP 이면 새 단계를 시작하지 않음. 실패 = 멈춤(재시도 없음).
set -u; set -o pipefail
R=/home1/irteam/data-vol1/src/HiP-AD_refactor
cd $R
source /home1/irteam/data-vol1/hipad_env.sh > /dev/null 2>&1 || { echo "hipad_env.sh 실패"; exit 1; }
cd $R
export PYTHONPATH=. CUDA_DEVICE_ORDER=PCI_BUS_ID OPENBLAS_CORETYPE=SkylakeX OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
W=results/b2d_action_head_20261202; LOG=$W/run_dump.log; STOP=$W/STOP; GPU=2; NSH=3
VAL_PID=${VAL_PID:?VAL_PID(이미 돌고 있는 val 기록 PID) 필요}
PY=/home1/irteam/data-vol1/anaconda3/envs/hipad_bw/bin/python
log() { echo "[$(date '+%F %T')] [B2D 행동 기록 2판] $*" | tee -a "$LOG"; }
if [ "${RUN_COPY:-0}" != 1 ]; then
    cp_=$W/run_dump_kf.$(date +%m%d_%H%M%S).sh; cp "$(readlink -f "$0")" "$cp_"; RUN_COPY=1 exec bash "$cp_" "$@"
fi
exec 8>"$W/.run_dump_kf.lock"; flock -n 8 || { echo "이미 실행 중"; exit 1; }
gpu_ok() { local f c; f=$(nvidia-smi -i $GPU --query-gpu=memory.free --format=csv,noheader,nounits | head -1); c=$(nvidia-smi -i $GPU | grep -c CarlaUE4); [ "$f" -ge $(( 12 * 1024 )) ] && [ "$c" = 0 ]; }
until gpu_ok; do [ -f "$STOP" ] && { log "STOP → 중지"; exit 3; }; log "GPU$GPU 여유 부족(필요 12 GB) 또는 CarlaUE4 → 5 분 뒤"; sleep 300; done
PIDS=()
for k in $(seq 0 $((NSH - 1))); do
    d=$W/dump_train_k$k
    if [ -f $d/DONE ]; then log "dump_train_k$k 완료본 → 재사용"; continue; fi
    [ -e $d ] && { log "$d 미완성으로 남아 있음 → 사람 확인 필요(덮어쓰지 않음) → 중지"; exit 4; }
    ( CUDA_VISIBLE_DEVICES=$GPU HIPAD_DAF_DETERMINISTIC=1 $PY tools/nusc_action_head/dump_b2d.py --split train --kf_shard $k/$NSH --out $d > $W/dump_train_k$k.log 2>&1 ) & PIDS+=($!)
    log "train 키프레임 흐름 샤드 $k/$NSH PID $! 로그 $W/dump_train_k$k.log"
done
rc=0; for p in "${PIDS[@]}"; do wait $p || rc=1; done
[ $rc = 0 ] || { log "train 기록 실패(로그 $W/dump_train_k*.log) → 중지"; exit 5; }
log "train 기록 완료: $(for k in $(seq 0 $((NSH - 1))); do tail -n 1 $W/dump_train_k$k.log; done | tr '\n' ' ')"
while kill -0 $VAL_PID 2>/dev/null; do [ -f "$STOP" ] && { log "STOP → 중지"; exit 3; }; sleep 120; done
[ -f $W/dump_val/DONE ] || { log "val 기록 프로세스가 DONE 없이 끝남(로그 $W/dump_val.log) → 중지"; exit 5; }
log "val 기록 완료: $(tail -n 1 $W/dump_val.log)"
[ -f "$STOP" ] && { log "STOP → 중지"; exit 3; }
log "prep_b2d(CPU)"
CUDA_VISIBLE_DEVICES="" $PY tools/nusc_action_head/prep_b2d.py >> $W/prep.log 2>&1 || { log "prep 실패(로그 $W/prep.log) → 중지"; exit 6; }
log "$(grep '^\[prep\]' $W/prep.log | tr '\n' ' ')"
CUDA_VISIBLE_DEVICES="" $PY tools/nusc_action_head/test_b2d_cpu.py >> $W/test_cpu.log 2>&1 || { log "단위 시험 실패(로그 $W/test_cpu.log) → 중지"; exit 7; }
log "단위 시험 통과($(grep -c '^ok' $W/test_cpu.log) 개)"
log "DUMP_PREP_DONE"
