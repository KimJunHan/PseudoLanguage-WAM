#!/bin/bash
# 수정(2026-12-01): 사용자 승인 12-01 "g6 재학습과 같이 돌려도 됨" — 기동 조건을 GPU2 메모리 여유(기록 예상 12 GB + 남김 30 GB) + GPU2 에 CarlaUE4 없음 으로 바꿈.
#   #이전 조건: g6 체인 잠금 해제 + GPU2 계산 프로세스 0. g6 학습 프로세스는 건드리지 않는다. 배치 1(원래도 1), 데이터로더 작업자 4, 시드 차례로.
# 신규(2026-12-01): 사용자 승인(12-01) — nuScenes train 부분집합 계획 질의 재기록(GPU2) → 질의 대조 재탐침(CPU). 문서 docs/teacher_linked_splat_meanflow_20261201.md §7.2.
#   기동 조건: g6 체인 잠금(results/nusc_dn_g6_20261201/.chain.lock) 이 풀리고 GPU2 에 계산 프로세스가 없을 때(5 분마다 확인, 상한 72 h).
#   GPU0·1·3 은 쓰지 않는다. STOP 파일이 있으면 멈춘다. 실패하면 재시도 없이 멈춘다(원인 확인).
set -u; set -o pipefail
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source /home1/irteam/data-vol1/hipad_env.sh > /dev/null 2>&1 || { echo "hipad_env.sh 실패"; exit 1; }
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
export PYTHONPATH=. CUDA_DEVICE_ORDER=PCI_BUS_ID OPENBLAS_CORETYPE=SkylakeX OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
W=results/teacher_splat_mf_20261201; LOG=$W/run_planq.log; STOP=$W/STOP_planq
LOCK=results/nusc_dn_g6_20261201/.chain.lock
CFG=configs/nuscenes/v2_teacher/stage2/test_e3_nuim.py
PY=/home1/irteam/data-vol1/anaconda3/envs/hipad_bw/bin/python
NPY=/home1/irteam/data-vol1/anaconda3/envs/navsim/bin/python
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
exec 9>"$W/.planq.lock"; flock -n 9 || { echo "이미 실행 중"; exit 1; }
t_start=$(date +%s)
NEED_MIB=$(( (12 + 30) * 1024 ))
gpu2_ok() {   # 여유 메모리 ≥ 42 GB 그리고 GPU2 에 CarlaUE4 없음
    local f c; f=$(nvidia-smi -i 2 --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    c=$(nvidia-smi -i 2 | grep -c CarlaUE4)
    [ "$f" -ge "$NEED_MIB" ] && [ "$c" = 0 ]
}
while :; do
    [ -f "$STOP" ] && { log "STOP → 중지"; exit 3; }
    gpu2_ok && break
    [ $(( $(date +%s) - t_start )) -gt 259200 ] && { log "72 h 대기 초과 → 중지"; exit 4; }
    log "대기: GPU2 여유 $(nvidia-smi -i 2 --query-gpu=memory.free --format=csv,noheader,nounits) MiB(필요 $NEED_MIB), CarlaUE4 $(nvidia-smi -i 2 | grep -c CarlaUE4)"; sleep 300
done
log "GPU2 기동 조건 충족"
run_dump() {   # run_dump <seed> <out> [추가 인자]
    local s=$1 out=$2; shift 2
    CUDA_VISIBLE_DEVICES=2 HIPAD_DAF_DETERMINISTIC=1 $PY tools/navsim/teacher_splat_mf/dump_nusc_planq.py "$CFG" \
        results/hipad_nusc_laq_v2_teacher_stage3_sft_mcmc_s$s/iter_7032_ema.pth results/eval_prevfinal_m${s}_ema_det_sel/splat_rescore_trainsel \
        --out "$out" --workers 4 "$@" >> "$out.log" 2>&1
}
mkdir -p $W/nusc_planq_smoke
run_dump 0 $W/nusc_planq_smoke --max_samples 20 || { log "스모크 실패(로그 $W/nusc_planq_smoke.log) → 중지"; exit 5; }
log "스모크 통과: $(tail -1 $W/nusc_planq_smoke.log)"
for s in 0 1 2; do
    [ -f "$STOP" ] && { log "STOP → 중지"; exit 3; }
    [ -f $W/nusc_planq_s$s/planq.npz ] && { log "s$s 이미 있음"; continue; }
    until gpu2_ok; do [ -f "$STOP" ] && { log "STOP → 중지"; exit 3; }; log "s$s 대기: GPU2 여유 부족 또는 CarlaUE4"; sleep 300; done
    mkdir -p $W/nusc_planq_s$s; log "s$s 기록 시작"
    run_dump $s $W/nusc_planq_s$s || { log "s$s 기록 실패(로그 $W/nusc_planq_s$s.log) → 중지"; exit 6; }
    log "s$s 끝: $(tail -1 $W/nusc_planq_s$s.log)"
done
log "재탐침(CPU 12 스레드)"
OMP_NUM_THREADS=12 nice -n 10 $NPY tools/navsim/teacher_splat_mf/probe_hidden_nusc_q.py 2>&1 | grep -v -i warn > $W/probe_nusc_q.log || { log "탐침 실패"; exit 7; }
log "탐침 끝: $(tail -1 $W/probe_nusc_q.log)"
log "PLANQ_DONE"
