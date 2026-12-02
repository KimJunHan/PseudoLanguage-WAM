#!/bin/bash
# 신규(2026-12-01): 교사 토큰 재선택 머리 2 단계 — prep(CPU) → select(train 교차 적합, GPU2) → final(train 전체 학습·val 예측) → judge(val 1 회).
#   사전 등록 docs/teacher_linked_splat_meanflow_20261201.md §7.4. 실행은 사본으로. 1 단계(run_teacher_rerank_20261201.sh)의 DUMP_DONE 과 교사 토큰 DONE 을 기다린다.
#   시드 3 개를 동시에(각 프로세스가 교사 토큰 10.5 GB 를 GPU 에 올림). STOP 파일이면 새 단계를 시작하지 않음. 실패하면 그 자리에서 멈춤(재시도 없음).
set -u; set -o pipefail
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source /home1/irteam/data-vol1/hipad_env.sh > /dev/null 2>&1 || { echo "hipad_env.sh 실패"; exit 1; }
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
export PYTHONPATH=. CUDA_DEVICE_ORDER=PCI_BUS_ID OPENBLAS_CORETYPE=SkylakeX OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
W=results/nusc_teacher_rerank_20261201; LOG=$W/run.log; STOP=$W/STOP
PY=/home1/irteam/data-vol1/anaconda3/envs/hipad_bw/bin/python
log() { echo "[$(date '+%F %T')] [머리] $*" | tee -a "$LOG"; }
exec 8>"$W/.head.lock"; flock -n 8 || { echo "이미 실행 중"; exit 1; }
cur() { awk '/전수 기록 시작/{buf=""} {buf=buf $0 "\n"} END{printf "%s", buf}' $LOG; }   # 가장 최근 1 단계 실행 구간만
until cur | grep -q "DUMP_DONE" && [ -f $W/teacher/DONE ]; do
    [ -f "$STOP" ] && { log "STOP → 중지"; exit 3; }
    cur | grep -q "일부 시드 실패\|기록 실패" && { log "1 단계 실패 표시 → 중지"; exit 4; }
    sleep 120
done
log "1 단계 끝 확인 → prep(CPU)"
for s in 0 1 2; do for sp in train val; do
    [ -f $W/prep_s${s}_$sp.npz ] && continue
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 nice -n 10 $PY tools/nusc_teacher_rerank/prep.py --seed $s --split $sp --workers 12 2>&1 | grep -v -i warn > $W/prep_s${s}_$sp.log \
        || { log "prep s$s $sp 실패 → 중지"; exit 5; }
    log "$(tail -1 $W/prep_s${s}_$sp.log)"
done; done
gpu_ok() { local f c; f=$(nvidia-smi -i 2 --query-gpu=memory.free --format=csv,noheader,nounits | head -1); c=$(nvidia-smi -i 2 | grep -c CarlaUE4); [ "$f" -ge $(( 3 * 16 * 1024 )) ] && [ "$c" = 0 ]; }
until gpu_ok; do [ -f "$STOP" ] && { log "STOP → 중지"; exit 3; }; log "GPU2 여유 부족(필요 48 GB) 또는 CarlaUE4 → 5 분 뒤"; sleep 300; done
for cmd in select final; do
    [ -f "$STOP" ] && { log "STOP → 중지"; exit 3; }
    log "$cmd 시작(시드 3 개 동시, 군 G/S/O 차례)"
    PIDS=()
    for s in 0 1 2; do
        ( for arm in G S O; do
              [ $cmd = select ] && [ -f $W/choice_s${s}_$arm.json ] && continue
              [ $cmd = final ] && [ -f $W/final_s${s}_$arm.npz ] && continue
              CUDA_VISIBLE_DEVICES=2 $PY tools/nusc_teacher_rerank/head.py $cmd $s $arm >> $W/head_${cmd}_s$s.log 2>&1 || exit 1
              log "$(grep "^\[$cmd s$s $arm\]" $W/head_${cmd}_s$s.log | tail -1)"
          done ) & PIDS+=($!)
    done
    rc=0; for p in "${PIDS[@]}"; do wait $p || rc=1; done
    [ $rc = 0 ] || { log "$cmd 실패(로그 $W/head_${cmd}_s*.log) → 중지"; exit 6; }
done
log "judge(val 1 회)"
CUDA_VISIBLE_DEVICES="" $PY tools/nusc_teacher_rerank/head.py judge > $W/judge.log 2>&1 || { log "judge 실패 → 중지"; exit 7; }
log "$(tail -1 $W/judge.log)"
log "HEAD_DONE"
