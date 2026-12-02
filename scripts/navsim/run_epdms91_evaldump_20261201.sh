#!/bin/bash
# 신규(2026-12-01): NAVSIM EPDMS ≥ 91 — navtest·navhard 에이전트 덤프(사용자 승인 12-01 09:3x, docs/navsim_epdms91_20261130.md §5).
#   run_epdms92_s3_agentdump_20261130.sh 사본 + mapdump(run.1127_2152.sh) 2 단계 작업 목록. 도구 dump_eval_split_agent.py(기준 navsim_pred.pkl 비트 일치 단언).
#   GPU0 만, 동시 4 샤드, STOP 파일, B2D DEVICE_LOST 가드. 승인 스위치 EPDMS91_EVALDUMP_APPROVED=1. 실행은 사본으로(results/navsim_epdms91_20261130/evaldump/run.<시각>.sh).
[ "${EPDMS91_EVALDUMP_APPROVED:-}" = 1 ] || { echo "승인 스위치 EPDMS91_EVALDUMP_APPROVED=1 없음 — 실행 안 함"; exit 2; }
set -u
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1
export HIPAD_DAF_DETERMINISTIC=1 CUDA_VISIBLE_DEVICES=0 HIPAD_ALLOW_GPU0=1 PYTHONPATH=. OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
unset EPDMS92_ALLOW_GPU2 HEADROOM_ALLOW_GPU
W=results/navsim_epdms91_20261130/evaldump
mkdir -p $W
CH=results/navsim_epdms90_20261123/chains_ext.npz
CFG=configs/navsim/v2_teacher/stage2/test_e3_nuim_gtfilt_vz0_b32.py
EV=evaluation/grpo_navsim_safe_20261116
CK() { echo results/grpo_navsim_safe_20261116/runs/full_s$1/final_ema.pth; }
NEED_GB=12; MARGIN_GB=10; SLOTS=4; WAIT_PID=${WAIT_PID:-0}
FOLDLOGS="results/b2d_closedloop_220_20261124/foldA_resume_20261126.log results/b2d_closedloop_220_20261124/foldB.log evaluation/b2d_grpo_full_s0_b2d220_foldA evaluation/b2d_grpo_full_s0_b2d220_foldB"
log() { echo "[$(date '+%F %T')] $*" | tee -a $W/run.log; }
devlost() { grep -rl --include="*.log" "VK_ERROR_DEVICE_LOST" $FOLDLOGS 2>/dev/null | wc -l; }
DL0=$(devlost)
PGS=""
kill_all() { for g in $PGS; do kill -TERM -- -$g 2>/dev/null; done; sleep 10; for g in $PGS; do kill -KILL -- -$g 2>/dev/null; done; }
guard() {
  [ -f $W/STOP ] && { log "STOP 파일 → 중지(덤프 그룹 종료)"; kill_all; echo AGENTDUMP_STOPPED >> $W/run.log; exit 3; }
  local n; n=$(devlost)
  [ "$n" -gt "$DL0" ] && { log "B2D 로그에 새 VK_ERROR_DEVICE_LOST($DL0→$n) → 중지(GPU0 덤프 정리)"; kill_all; echo AGENTDUMP_DEVLOST >> $W/run.log; exit 4; }
  return 0
}
free_gb() { echo $(( $(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits | head -1) / 1024 )); }
wait_gpu0() {
  while [ "$WAIT_PID" -gt 0 ] && kill -0 $WAIT_PID 2>/dev/null; do guard; log "대기: 선행 작업(PID $WAIT_PID) 진행 중 → 600 초 뒤"; sleep 600; done
  while :; do guard; local f; f=$(free_gb)
    [ "$f" -ge $((NEED_GB + MARGIN_GB)) ] && { log "GPU0 여유 ${f} GB ≥ $((NEED_GB + MARGIN_GB)) → $1 시작"; return 0; }
    log "GPU0 여유 ${f} GB < $((NEED_GB + MARGIN_GB)) → 600 초 뒤"; sleep 600
  done
}
# 작업 목록 실행: 동시 SLOTS 개, 60 초마다 guard. 실패 하나라도 있으면 중지(재시도·건너뛰기 없음 — 원인 확인 뒤 수동 재실행, 끝난 덩어리는 이어짐).
run_jobs() {  # 인자: "이름|명령" …
  local -a Q=("$@"); local -A P=(); local rc=0 i=0 name cmd pid
  while [ $i -lt ${#Q[@]} ] || [ ${#P[@]} -gt 0 ]; do
    guard
    while [ $i -lt ${#Q[@]} ] && [ ${#P[@]} -lt $SLOTS ]; do
      name=${Q[$i]%%|*}; cmd=${Q[$i]#*|}; i=$((i + 1))
      if [ -f $W/$name/DONE ]; then log "$name 이미 끝남"; continue; fi
      setsid bash -c "$cmd" >> $W/$name.log 2>&1 < /dev/null &
      pid=$!; P[$pid]=$name; PGS="$PGS $pid"; log "$name 시작(PGID $pid)"
    done
    sleep 60
    for pid in "${!P[@]}"; do
      if ! kill -0 $pid 2>/dev/null; then
        wait $pid; local r=$?; name=${P[$pid]}; unset "P[$pid]"
        if [ $r = 0 ] && [ -f $W/$name/DONE ]; then log "$name 끝(rc 0)"; else log "$name 실패 rc=$r → 남은 작업 정리 후 중지"; rc=1; fi
      fi
    done
    if [ $rc != 0 ]; then kill_all; return 1; fi
  done
  return 0
}
log "=== navtest·navhard 에이전트 덤프 시작 (DEVICE_LOST 기준 파일 수 $DL0) ==="
J2=()
for s in 0 1 2; do
  J2+=("navtest_s$s|python tools/navsim/epdms92/dump_eval_split_agent.py $CFG $(CK $s) --ref-pred $EV/full_s$s/navsim_pred.pkl --out $W/navtest_s$s --workers 4")
done
for s in 0 1 2; do
  J2+=("navhard_s$s|python tools/navsim/epdms92/dump_eval_split_agent.py $EV/full_s${s}_navhard/navhard_test_cfg.py $(CK $s) --ref-pred $EV/full_s${s}_navhard/navsim_pred.pkl --out $W/navhard_s$s --workers 4")
done
wait_gpu0 "navtest·navhard 덤프"
run_jobs "${J2[@]}" || { echo EVALDUMP_FAILED >> $W/run.log; exit 1; }
echo EVALDUMP_ALL_DONE >> $W/run.log
log "=== navtest·navhard 에이전트 덤프 끝 ==="
