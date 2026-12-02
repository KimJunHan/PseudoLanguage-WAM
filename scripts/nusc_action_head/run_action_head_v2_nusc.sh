#!/bin/bash
# 신규(2026-12-02): 행동 토큰 주행 머리 v2 nuScenes — select → final → judge(val 1 회). 사전 등록 docs/action_head_v2_20261202.md. (v1 run_action_head_nusc.sh 사본)
#   실행은 사본으로(results/nusc_action_head_v2_20261202/run_action.<시각>.sh). GPU3(사용자 승인). STOP 파일이면 새 단계를 시작하지 않음. 실패 시 멈춤(재시도 없음).
set -u; set -o pipefail
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source /home1/irteam/data-vol1/hipad_env.sh > /dev/null 2>&1 || { echo "hipad_env.sh 실패"; exit 1; }
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
export PYTHONPATH=. CUDA_DEVICE_ORDER=PCI_BUS_ID OPENBLAS_CORETYPE=SkylakeX OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
W=results/nusc_action_head_v2_20261202; LOG=$W/run.log; STOP=$W/STOP
PY=/home1/irteam/data-vol1/anaconda3/envs/hipad_bw/bin/python
log() { echo "[$(date '+%F %T')] [행동v2] $*" | tee -a "$LOG"; }
exec 8>"$W/.run.lock"; flock -n 8 || { echo "이미 실행 중"; exit 1; }
sha256sum -c $W/prereg.sha256 >/dev/null || { log "사전 등록 문서 해시 불일치 → 중지"; exit 2; }
for s in 0 1 2; do for sp in train val; do [ -f $W/act_s${s}_$sp.npz ] || { log "act_s${s}_$sp 없음 → 중지"; exit 2; }; done; done
gpu_ok() { local f c; f=$(nvidia-smi -i 3 --query-gpu=memory.free --format=csv,noheader,nounits | head -1); c=$(nvidia-smi -i 3 | grep -c CarlaUE4); [ "$f" -ge $(( 12 * 1024 )) ] && [ "$c" = 0 ]; }
until gpu_ok; do [ -f "$STOP" ] && { log "STOP → 중지"; exit 3; }; log "GPU3 여유 부족(필요 12 GB) 또는 CarlaUE4 → 5 분 뒤"; sleep 300; done
for cmd in select final; do
    [ -f "$STOP" ] && { log "STOP → 중지"; exit 3; }
    log "$cmd 시작(시드 3 개 동시, 군 G/S/O 차례)"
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
    [ $rc = 0 ] || { log "$cmd 실패 또는 STOP(로그 $W/head_${cmd}_s*.log) → 중지"; exit 6; }
done
[ -f "$STOP" ] && { log "STOP → 중지"; exit 3; }
log "judge(val 1 회)"
CUDA_VISIBLE_DEVICES="" $PY tools/nusc_action_head/head_v2.py judge > $W/judge.log 2>&1 || { log "judge 실패 → 중지"; exit 7; }
log "$(tail -1 $W/judge.log)"
log "ACTION_DONE"
