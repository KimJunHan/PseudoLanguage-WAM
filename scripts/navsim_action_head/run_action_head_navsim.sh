#!/bin/bash
# 신규(2026-12-02): 행동 토큰 주행 머리 v2 NAVSIM — 덤프 끝 대기 → prep → select(navtrain 2 겹) → final → 복호 궤적 EPDMS 채점 → judge(1 회).
#   사전 등록 docs/navsim_action_head_20261202.md (+ 상위 docs/action_head_v2_20261202.md). 실행은 사본으로. GPU3(NAVSIM 전용). STOP 파일이면 새 단계 시작 안 함. 실패 시 멈춤.
set -u; set -o pipefail
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source /home1/irteam/data-vol1/hipad_env.sh > /dev/null 2>&1 || { echo "hipad_env.sh 실패"; exit 1; }
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
export PYTHONPATH=. CUDA_DEVICE_ORDER=PCI_BUS_ID OPENBLAS_CORETYPE=SkylakeX OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
W=results/navsim_action_head_20261202; LOG=$W/run.log; STOP=$W/STOP
PY=/home1/irteam/data-vol1/anaconda3/envs/hipad_bw/bin/python
export ACTION_DS=navsim ACTION_W=$W ACTION_EVAL_SPLITS=navtest,navhard
log() { echo "[$(date '+%F %T')] [행동v2 NAVSIM] $*" | tee -a "$LOG"; }
exec 8>"$W/.run.lock"; flock -n 8 || { echo "이미 실행 중"; exit 1; }
sha256sum -c $W/prereg.sha256 >/dev/null || { log "사전 등록 해시 불일치 → 중지"; exit 2; }
sha256sum -c results/nusc_action_head_v2_20261202/prereg.sha256 >/dev/null || { log "상위 v2 해시 불일치 → 중지"; exit 2; }
until grep -q NAVTRAIN_REST_DUMP_DONE $W/navtrain_dump/run.log 2>/dev/null; do
  [ -f "$STOP" ] && { log "STOP → 중지"; exit 3; }
  grep -q "실패\|STOP" $W/navtrain_dump/run.log && { log "덤프 실패/중지 기록 → 중지"; exit 4; }
  sleep 600
done
[ -f $W/teacher_act.npz ] || { log "teacher_act.npz 없음 → 중지"; exit 4; }
log "prep students"
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 $PY tools/nusc_action_head/prep_navsim.py students >> $W/prep_students.log 2>&1 || { log "prep 실패 → 중지"; exit 5; }
log "$(grep 단언 $W/prep_students.log | tail -1)"
gpu_ok() { local f c; f=$(nvidia-smi -i 3 --query-gpu=memory.free --format=csv,noheader,nounits | head -1); c=$(nvidia-smi -i 3 | grep -c CarlaUE4); [ "$f" -ge $(( 16 * 1024 )) ] && [ "$c" = 0 ]; }
until gpu_ok; do [ -f "$STOP" ] && { log "STOP"; exit 3; }; log "GPU3 여유 < 16 GB 또는 CarlaUE4 → 5 분 뒤"; sleep 300; done
for cmd in select final; do
  [ -f "$STOP" ] && { log "STOP → 중지"; exit 3; }
  log "$cmd 시작(시드 3 개 동시)"
  PIDS=()
  for s in 0 1 2; do
    ( for arm in G S O; do
        [ -f "$STOP" ] && exit 3
        [ $cmd = select ] && [ -f $W/choice_s${s}_$arm.json ] && continue
        [ $cmd = final ] && [ -f $W/final_s${s}_$arm.npz ] && continue
        CUDA_VISIBLE_DEVICES=3 ACTION_ALLOW_GPU=3 $PY tools/nusc_action_head/head_v2.py $cmd $s $arm >> $W/head_${cmd}_s$s.log 2>&1 || exit 1
        log "$(grep "^\[$cmd s$s $arm\]" $W/head_${cmd}_s$s.log | tail -1)"
      done ) & PIDS+=($!)
  done
  rc=0; for p in "${PIDS[@]}"; do wait $p || rc=1; done
  [ $rc = 0 ] || { log "$cmd 실패 또는 STOP → 중지"; exit 6; }
done
[ -f "$STOP" ] && { log "STOP → 중지"; exit 3; }
log "preds·채점(공식 devkit, CPU 8 × 6)"
CUDA_VISIBLE_DEVICES="" $PY tools/nusc_action_head/judge_navsim.py preds >> $W/judge_steps.log 2>&1 || { log "preds 실패"; exit 7; }
CUDA_VISIBLE_DEVICES="" $PY tools/nusc_action_head/judge_navsim.py score >> $W/judge_steps.log 2>&1 || { log "채점 실패"; exit 7; }
CUDA_VISIBLE_DEVICES="" $PY tools/nusc_action_head/judge_navsim.py judge > $W/judge.log 2>&1 || { log "judge 실패"; exit 7; }
log "$(tail -1 $W/judge.log)"
log "ACTION_V2_NAVSIM_DONE"
