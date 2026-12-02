#!/bin/bash
# 수정(2026-10-23): 사용자 결정 "비교 1회 추가" — 기여 3(지도 정렬·선택적 가우시안 잡음) 효과 비교용 2단계.
#   본 2단계(configs/nuscenes/v2_teacher/stage2/train.py)와 같은 1단계 체크포인트·레시피·평가, 계획 확산 잡음만
#   DiffusionDrive 원래 방식(train_noise_dd.py). 출력: results/$S2D, evaluation/$S2D (본 런과 다른 이름 → 덮어쓰기 없음).
#   본 2단계 학습이 끝난 뒤 시작(같은 GPU1, VRAM 여유 확인). 사용: bash scripts/nuscenes/run_v2_teacher_noise_dd.sh
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
S1=hipad_nusc_laq_v2_teacher_stage1
S2D=hipad_nusc_laq_v2_teacher_stage2_noise_dd
wait_gpu() {
    local need=$1 what=$2 free
    while : ; do
        free=$(( $(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.free --format=csv,noheader,nounits | head -1) / 1024 ))
        [ "$free" -ge "$need" ] && { log "$what: GPU$CUDA_VISIBLE_DEVICES 여유 ${free} GiB ≥ ${need} GiB → 시작"; return 0; }
        log "$what: GPU$CUDA_VISIBLE_DEVICES 여유 ${free} GiB < ${need} GiB → 10분 뒤 다시 확인"; sleep 600
    done
}
check_gpu 0
[ -f "results/$S1/latest.pth" ] || die "1단계 체크포인트 없음: results/$S1/latest.pth"
wait_gpu "${WAIT_S2_GB:-40}" "비교 2단계 학습"
run_train configs/nuscenes/v2_teacher/stage2/train_noise_dd.py "results/$S2D" || die "비교 2단계 학습 실패"
wait_gpu "${WAIT_EVAL_GB:-20}" "비교 2단계 평가"
run_eval configs/nuscenes/v2_teacher/stage2/test_noise_dd.py "results/$S2D/latest.pth" "evaluation/$S2D" || die "비교 2단계 평가 실패"
log "계획 평가(nuScenes L2 / 충돌, SparseDrive 프로토콜)"
$PY tools/eval_nusc_planning.py configs/nuscenes/v2_teacher/stage2/test_noise_dd.py "evaluation/$S2D/results.pkl" \
    --out "evaluation/$S2D/planning_nusc.json" || die "비교 계획 평가 실패"
log "비교 2단계 완료"
