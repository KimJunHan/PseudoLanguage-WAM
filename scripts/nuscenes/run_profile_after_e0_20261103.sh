#!/bin/bash
# 수정(2026-11-03): 사용자 지시 "파이썬 그대로 프로파일링" — E0 1단계 4-GPU 오케스트레이터(run_stage1_e0_ddp4_20261102.sh)가
#   학습·재시작·원/EMA 평가까지 끝나고 GPU1(nuScenes 전용)이 비면, 2단계 E3 EMA(계획까지 포함한 전체 추론 모델)를 GPU1 단독으로 프로파일링.
#   순서: config fp16(평가와 같음) → fp32 → nsys 타임라인(fp16, 모듈 측정 구간만). 결과 results/profile/.
#   nsys 는 별도 환경 hipad_cpp(학습 환경 hipad_bw 는 건드리지 않음)의 것을 쓴다.
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
export CUDA_VISIBLE_DEVICES=1
NSYS=/home1/irteam/data-vol1/anaconda3/envs/hipad_cpp/bin/nsys
CFG=configs/nuscenes/v2_teacher/stage2/test_e3.py
CK=results/hipad_nusc_laq_v2_teacher_stage2_e3/iter_35160_ema.pth
O=results/profile/stage2_e3_ema; mkdir -p $O
[ -f $CK ] || { log "[중단] 체크포인트 없음 $CK"; exit 1; }
while pgrep -f "^bash scripts/nuscenes/run_stage1_e0_ddp4_20261102\.sh" > /dev/null; do sleep 300; done
grep -q "=== 완료" results/cloud_ddp4_e0_stage1.log || { log "[중단] E0 오케스트레이터가 완료 없이 끝남 — 수동 확인"; exit 1; }
log "E0 오케스트레이터 완료 확인"
while : ; do
    used=$(nvidia-smi -i 1 --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "$used" -lt 2000 ] && break
    log "GPU1 사용 중 ${used} MiB — 단독 측정을 위해 대기"; sleep 300
done
for M in config_fp16 fp32; do
    EXTRA=(); [ $M = fp32 ] && EXTRA=(--fp32)
    log "프로파일 $M 시작"
    $PY tools/profile_gpu.py $CFG $CK --out $O/$M "${EXTRA[@]}" > $O/$M.log 2>&1 || log "프로파일 $M 실패"
done
log "nsys 타임라인 시작"
$NSYS profile --trace=cuda,nvtx,cudnn,cublas,osrt --capture-range=cudaProfilerApi --capture-range-end=stop \
    --cuda-memory-usage=true --force-overwrite=true -o $O/nsys_fp16 \
    $PY tools/profile_gpu.py $CFG $CK --out $O/nsys_run --nsys --n 50 > $O/nsys.log 2>&1 || log "nsys 실패"
$NSYS stats --report cuda_gpu_kern_sum,nvtx_sum,cuda_gpu_mem_time_sum --format csv -o $O/nsys_fp16 $O/nsys_fp16.nsys-rep >> $O/nsys.log 2>&1 || log "nsys stats 실패"
log "=== 프로파일 완료: $O ==="
