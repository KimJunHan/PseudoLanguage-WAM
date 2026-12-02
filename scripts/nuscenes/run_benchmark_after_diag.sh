#!/bin/bash
# 수정(2026-10-29): 사용자 지시 "측정 스크립트 새로 만들어서 내일 새벽에 재자" — E0~E3(run_diag_s1_20ep.sh, 학습+평가)이 모두 끝나 GPU1 이 비면
#   2단계 최종(selective Gaussian, iter_35160) 추론 시간을 GPU1 단독으로 잰다. 평가와 같은 정밀도(config fp16 wrap) → 전부 fp32 순서.
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
export CUDA_VISIBLE_DEVICES=1
CK=/home1/irteam/data-vol1/dl/runs_ckpt/stage2_final/iter_35160.pth
O=results/benchmark; mkdir -p $O
while pgrep -f run_diag_s1_20ep.sh > /dev/null; do sleep 120; done
log "E0~E3 종료 확인"
while : ; do
    used=$(nvidia-smi -i 1 --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "$used" -lt 2000 ] && break
    log "GPU1 사용 중 ${used} MiB — 단독 측정을 위해 대기"; sleep 300
done
for M in config_fp16 fp32; do
    EXTRA=(); [ $M = fp32 ] && EXTRA=(--fp32)
    log "추론 시간 측정 $M 시작 (GPU1 단독)"
    $PY tools/benchmark_latency.py configs/nuscenes/v2_teacher/stage2/test.py $CK --out $O/nusc_stage2_final_$M.json --warmup 30 --n 300 "${EXTRA[@]}" \
        > $O/nusc_stage2_final_$M.log 2>&1 || log "측정 $M 실패"
    log "추론 시간 측정 $M 종료"
done
