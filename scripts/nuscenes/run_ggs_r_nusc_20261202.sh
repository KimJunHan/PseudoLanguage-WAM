#!/bin/bash
# 신규(2026-12-02): GGS-R 실행기 — docs/ggs_r_nusc_20261202.md §6. 원본은 편집용, 실행은 results/ggs_r_nusc_20261202/run.<시각>.sh 사본으로.
#   사용: GGSR_GPU=<0|3> setsid nohup bash results/ggs_r_nusc_20261202/run.<시각>.sh > results/ggs_r_nusc_20261202/run.stdout.log 2>&1 &
source /home1/irteam/data-vol1/hipad_env.sh
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
export PYTHONPATH=. CUDA_DEVICE_ORDER=PCI_BUS_ID OPENBLAS_CORETYPE=SkylakeX OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
W=results/ggs_r_nusc_20261202; LOG=$W/run.log; STOP=$W/STOP
PY=/home1/irteam/data-vol1/anaconda3/envs/hipad_bw/bin/python
GPU=${GGSR_GPU:?GGSR_GPU 지정 필요(0 또는 3)}
[ "$GPU" = 0 ] || [ "$GPU" = 3 ] || { echo "GPU0/3 만"; exit 2; }
log() { echo "[$(date '+%F %T')] [GGS-R] $*" | tee -a "$LOG"; }
exec 8>"$W/.run.lock"; flock -n 8 || { echo "이미 실행 중"; exit 1; }
[ -f $W/prereg.json ] || { log "prereg.json 없음 → 중지"; exit 3; }
gpu_ok() { local f c; f=$(nvidia-smi -i $GPU --query-gpu=memory.free --format=csv,noheader,nounits | head -1); c=$(nvidia-smi -i $GPU | grep -c CarlaUE4); [ "$f" -ge $(( 50 * 1024 )) ] && [ "$c" = 0 ]; }
until gpu_ok; do [ -f "$STOP" ] && { log "STOP → 중지"; exit 3; }; log "GPU$GPU 여유 < 50 GB 또는 CarlaUE4 → 5 분 뒤"; sleep 300; done
log "기동 GPU$GPU (pid $$)"
for cmd in select final; do
    [ -f "$STOP" ] && { log "STOP → 중지"; exit 3; }
    log "$cmd 시작(학생 시드 3 개 동시, 군 A→H→Z→U)"
    PIDS=()
    for s in 0 1 2; do
        ( for arm in A H Z U; do
              [ -f "$STOP" ] && exit 3
              [ $cmd = select ] && [ -f $W/choice_s${s}_$arm.json ] && continue
              [ $cmd = final ] && [ -f $W/final_s${s}_$arm.npz ] && continue
              CUDA_VISIBLE_DEVICES=$GPU GGSR_ALLOW_GPU=$GPU $PY tools/nusc_ggs_rerank/head_ggs.py $cmd $s $arm 2>&1 | grep -v -i "warn\|T\[b:b" >> $W/head_${cmd}_s$s.log
              [ ${PIPESTATUS[0]} = 0 ] || exit 1
              log "$(grep "^\[$cmd s$s $arm\]" $W/head_${cmd}_s$s.log | tail -1)"
          done ) & PIDS+=($!)
    done
    rc=0; for p in "${PIDS[@]}"; do wait $p || rc=1; done
    [ $rc = 0 ] || { log "$cmd 실패(로그 $W/head_${cmd}_s*.log) → 중지"; exit 6; }
done
log "judge(val 1 회)"
CUDA_VISIBLE_DEVICES="" $PY tools/nusc_ggs_rerank/head_ggs.py judge 2>&1 | grep -v -i warn > $W/judge.log
[ -f $W/judge.json ] || { log "judge 실패 → 중지"; exit 7; }
log "$(tail -1 $W/judge.log)"
log "GGSR_DONE"
