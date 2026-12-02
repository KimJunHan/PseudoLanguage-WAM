#!/bin/bash
# 신규(2026-11-27): NAVSIM EPDMS ≥ 92 선택지 (1) "예측 지도 DAC·DDC·LK 특징" — 현재 최종 GRPO 3 시드(full_s{0,1,2} final_ema)의 예측 지도 재덤프(GPU0, 추론 전용).
#   사용자 승인 11-27 "진행하자". 문서 docs/navsim_epdms92_20261127.md §7.
#   덤프 도구: tools/navsim/epdms92/dump_chain_windows_map.py · dump_eval_split_map.py (원본 사본 + 지도 출력 기록만 추가;
#   스모크 results/navsim_epdms92_20261127/map_smoke 에서 기존 키 전부 기존 덤프와 비트 동일 확인).
#   1단계: navtrain 사슬 창 chains_ext.npz 전체(45,210 창 = tune 36,205 + held 9,005) × 3 시드 = 샤드 6 개, 동시 4 개(각 --max-gpu-gb 3 → 합 ≤ 12 GB).
#   2단계: navtest·navhard 덤프 × 3 시드(기준 navsim_pred.pkl 과 비트 일치 단언), 동시 4 개.
#   GPU0 규칙(main 지시 11-27):
#     - 지도 확산 관문(PID 700400, ~11-28 밤) 이 끝나고 GPU0 여유 ≥ 필요(12 GB) + 10 GB 일 때만 시작(10 분 간격 확인). 단계마다 다시 확인.
#     - B2D fold A/B 로그에 새 VK_ERROR_DEVICE_LOST 가 생기면 즉시 모든 덤프를 끝내고 멈춘다(scripts/nuscenes/dn_gate_run_20261126.run.sh 의 가드 사본, 60 초 간격 감시).
#     - 중지: touch results/navsim_epdms92_20261127/mapdump/STOP (감시 루프가 60 초 안에 덤프 그룹 종료).
#   덤프는 덩어리(2,500 창) 단위로 이어 할 수 있다(끝난 덩어리 건너뜀). 실행은 사본으로(…/mapdump/run.<시각>.sh).
set -u
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1
export HIPAD_DAF_DETERMINISTIC=1 CUDA_VISIBLE_DEVICES=0 HIPAD_ALLOW_GPU0=1 PYTHONPATH=. OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
unset EPDMS92_ALLOW_GPU2 HEADROOM_ALLOW_GPU
W=results/navsim_epdms92_20261127/mapdump
mkdir -p $W
CH=results/navsim_epdms90_20261123/chains_ext.npz
CFG=configs/navsim/v2_teacher/stage2/test_e3_nuim_gtfilt_vz0_b32.py
EV=evaluation/grpo_navsim_safe_20261116
CK() { echo results/grpo_navsim_safe_20261116/runs/full_s$1/final_ema.pth; }
NEED_GB=12; MARGIN_GB=10; SLOTS=4; WAIT_PID=${WAIT_PID:-700400}
FOLDLOGS="results/b2d_closedloop_220_20261124/foldA_resume_20261126.log results/b2d_closedloop_220_20261124/foldB.log evaluation/b2d_grpo_full_s0_b2d220_foldA evaluation/b2d_grpo_full_s0_b2d220_foldB"
log() { echo "[$(date '+%F %T')] $*" | tee -a $W/run.log; }
devlost() { grep -rl --include="*.log" "VK_ERROR_DEVICE_LOST" $FOLDLOGS 2>/dev/null | wc -l; }
DL0=$(devlost)
PGS=""
kill_all() { for g in $PGS; do kill -TERM -- -$g 2>/dev/null; done; sleep 10; for g in $PGS; do kill -KILL -- -$g 2>/dev/null; done; }
guard() {
  [ -f $W/STOP ] && { log "STOP 파일 → 중지(덤프 그룹 종료)"; kill_all; echo MAPDUMP_STOPPED >> $W/run.log; exit 3; }
  local n; n=$(devlost)
  [ "$n" -gt "$DL0" ] && { log "B2D 로그에 새 VK_ERROR_DEVICE_LOST($DL0→$n) → 중지(GPU0 덤프 정리)"; kill_all; echo MAPDUMP_DEVLOST >> $W/run.log; exit 4; }
  return 0
}
free_gb() { echo $(( $(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits | head -1) / 1024 )); }
wait_gpu0() {
  while kill -0 $WAIT_PID 2>/dev/null; do guard; log "대기: 지도 확산 관문(PID $WAIT_PID) 진행 중 → 600 초 뒤"; sleep 600; done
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
log "=== 지도 재덤프 시작 (DEVICE_LOST 기준 파일 수 $DL0, 대기 PID $WAIT_PID) ==="
read NTUNE NALL < <(python -c "
import json,numpy as np; m=json.load(open('results/navsim_epdms90_20261123/chains_ext.json')); z=np.load('$CH')
nt=m['n_tune_new']+m['n_tune_old']; assert (z['split'][:nt]=='tune').all() and (z['split'][nt:]=='held').all(); print(nt, m['n'])")
H=$((NALL / 2))
J1=()
for s in 0 1 2; do
  J1+=("s${s}_a|python tools/navsim/epdms92/dump_chain_windows_map.py $CFG $(CK $s) --chains $CH --out $W/s${s}_a --start 0 --count $H --workers 4 --max-gpu-gb 3")
  J1+=("s${s}_b|python tools/navsim/epdms92/dump_chain_windows_map.py $CFG $(CK $s) --chains $CH --out $W/s${s}_b --start $H --count $((NALL - H)) --workers 4 --max-gpu-gb 3")
done
wait_gpu0 "1단계(navtrain 사슬 창 NTUNE=$NTUNE NALL=$NALL)"
run_jobs "${J1[@]}" || { echo MAPDUMP_STAGE1_FAILED >> $W/run.log; exit 1; }
echo MAPDUMP_STAGE1_DONE >> $W/run.log
J2=()
for s in 0 1 2; do
  J2+=("navtest_s$s|python tools/navsim/epdms92/dump_eval_split_map.py $CFG $(CK $s) --ref-pred $EV/full_s$s/navsim_pred.pkl --out $W/navtest_s$s --workers 4")
done
for s in 0 1 2; do
  J2+=("navhard_s$s|python tools/navsim/epdms92/dump_eval_split_map.py $EV/full_s${s}_navhard/navhard_test_cfg.py $(CK $s) --ref-pred $EV/full_s${s}_navhard/navsim_pred.pkl --out $W/navhard_s$s --workers 4")
done
wait_gpu0 "2단계(navtest·navhard 덤프 — 추론만, 채점·적용은 held 통과 뒤)"
run_jobs "${J2[@]}" || { echo MAPDUMP_STAGE2_FAILED >> $W/run.log; exit 1; }
echo MAPDUMP_ALL_DONE >> $W/run.log
log "=== 지도 재덤프 끝 ==="
