#!/bin/bash
# 신규(2026-12-01): 사용자 승인 12-01 19 시 "진행하자" — nuScenes 교사 토큰 계획 모드 재선택 머리 1 단계(계획 질의 전수 기록, GPU2).
#   사전 등록 docs/teacher_linked_splat_meanflow_20261201.md §7.4. 원본은 편집 가능, 실행은 사본(run_rerank.<시각>.sh)으로.
#   g6 2 단계 재학습과 동시 실행(12-01 16:43–18:03 같은 규모 기록 동시 실행 실측: g6 1.07 → ≈1.30 s/it).
#   기동·각 단계 조건: GPU2 여유 ≥ 42 GB 그리고 GPU2 에 CarlaUE4 없음. 기록은 시드 3 개 동시(배치 1, 작업자 4) — 19:2x 수정.
#   지도 관문 대기기(map_gap_gate_gpu2_20261201.run_1201_1643.sh)는 GPU2 에 남의 연산 프로세스가 있으면 새 단계를 시작하지 않는다 → 이 기록이 끝날 때까지 자연히 뒤로 밀린다.
#   STOP 파일이면 새 단계를 시작하지 않음. 실패하면 재시도 없이 멈춤(원인 확인). GPU0·1·3 은 쓰지 않는다.
set -u; set -o pipefail
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source /home1/irteam/data-vol1/hipad_env.sh > /dev/null 2>&1 || { echo "hipad_env.sh 실패"; exit 1; }
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
export PYTHONPATH=. CUDA_DEVICE_ORDER=PCI_BUS_ID OPENBLAS_CORETYPE=SkylakeX OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
W=results/nusc_teacher_rerank_20261201; LOG=$W/run.log; STOP=$W/STOP
CFG=configs/nuscenes/v2_teacher/stage2/test_e3_nuim.py
PY=/home1/irteam/data-vol1/anaconda3/envs/hipad_bw/bin/python
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
mkdir -p $W
exec 9>"$W/.run.lock"; flock -n 9 || { echo "이미 실행 중"; exit 1; }
NEED_MIB=$(( (12 + 30) * 1024 ))
gpu2_ok() {
    local f c; f=$(nvidia-smi -i 2 --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    c=$(nvidia-smi -i 2 | grep -c CarlaUE4)
    [ "$f" -ge "$NEED_MIB" ] && [ "$c" = 0 ]
}
wait_ok() { until gpu2_ok; do [ -f "$STOP" ] && { log "STOP → 중지"; exit 3; }; log "대기($1): GPU2 여유 부족 또는 CarlaUE4"; sleep 300; done; }
run_dump() {   # run_dump <seed> <split> <out> [추가 인자]
    local s=$1 sp=$2 out=$3; shift 3
    local extra=()
    [ "$sp" = train ] && extra=(--planq results/teacher_splat_mf_20261201/nusc_planq_s$s/planq.npz)
    CUDA_VISIBLE_DEVICES=2 HIPAD_DAF_DETERMINISTIC=1 $PY tools/nusc_teacher_rerank/dump_full.py "$CFG" \
        results/hipad_nusc_laq_v2_teacher_stage3_sft_mcmc_s$s/iter_7032_ema.pth --split $sp \
        --seed_dir results/eval_prevfinal_m${s}_ema_det_sel --out "$out" --workers 4 "${extra[@]}" "$@" >> "$out.log" 2>&1
}
log "=== 교사 토큰 재선택 머리 — 전수 기록 시작 (사전 등록 §7.4) ==="
wait_ok 스모크
for sp in train val; do
    mkdir -p $W/smoke_$sp
    run_dump 0 $sp $W/smoke_$sp --max_samples 40 || { log "스모크 $sp 실패(로그 $W/smoke_$sp.log) → 중지"; exit 5; }
    log "스모크 $sp 통과: $(tail -1 $W/smoke_$sp.log)"
done
# 수정(2026-12-01 19:2x): 사용자 결정 12-01 19시 "메모리 여유가 있으면 한 GPU 에서 여러 작업 동시" — 시드 3 개를 동시에(각 ≈ 12 GB), 시드 안에서는 train → val.
seed_chain() {
    local s=$1 sp o
    for sp in train val; do
        [ -f "$STOP" ] && { log "STOP → s$s 중지"; return 3; }
        o=$W/dump_s${s}_$sp
        [ -f $o/dump.pt ] && { log "s$s $sp 이미 있음"; continue; }
        wait_ok "s$s $sp"
        mkdir -p $o; log "s$s $sp 기록 시작"
        run_dump $s $sp $o || { log "s$s $sp 기록 실패(로그 $o.log) → 이 시드 중지"; return 6; }
        log "s$s $sp 끝: $(tail -1 $o.log)"
    done
}
PIDS=()
for s in 0 1 2; do seed_chain $s & PIDS+=($!); sleep 90; done
rc=0; for p in "${PIDS[@]}"; do wait $p || rc=1; done
[ $rc = 0 ] || { log "일부 시드 실패 → 중지"; exit 6; }
log "DUMP_DONE"
