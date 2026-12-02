#!/bin/bash
# 수정(2026-10-19): 사용자 결정 — 언어 토큰 자리에 LiDAR/레이더 토큰만 바꿔 넣는 비교(인코더 함께 학습)
#   카메라+LiDAR 토큰 / 카메라+레이더 토큰 1·2단계 학습·평가. 단계 구성은 run_v2_teacher.sh 와 같다
#   (1단계 학습 → 1단계 평가를 뒤에서 시작 → 2단계 학습(load_from = 같은 센서 1단계) → 2단계 평가·계획 평가 → 1단계 평가 성공 확인).
#   config  configs/nuscenes/token_<lidar|radar>/stage{1,2}/{train,test}.py
#   출력    results/hipad_nusc_token_<lidar|radar>_stage{1,2}/ (학습), evaluation/hipad_nusc_token_<lidar|radar>_stage{1,2}/ (평가)
#   GPU1 전용(scripts/common.sh: CUDA_VISIBLE_DEVICES 기본 1, GPU0 이 들어 있으면 거부). 단계 하나라도 실패하면 멈춘다.
#   사용: bash scripts/nuscenes/run_token_sensor.sh lidar
#         bash scripts/nuscenes/run_token_sensor.sh radar
#         STAGES="s2_train s2_infer" bash scripts/nuscenes/run_token_sensor.sh lidar   (일부 단계만)
#   ⚠ 실질 학습 기동은 사용자 승인 사항(CLAUDE.md).
source "$(dirname "$0")/../common.sh"
set -e
M=${1:-}
case "$M" in
    lidar|radar) ;;
    *) die "사용: $0 <lidar|radar>  (받은 값: '$M')" ;;
esac
CFG=configs/nuscenes/token_$M
S1=hipad_nusc_token_${M}_stage1
S2=hipad_nusc_token_${M}_stage2
for f in data/infos/nuscenes_fusion_infos_train.pkl data/infos/nuscenes_fusion_infos_val.pkl; do
    [ -f "$f" ] || die "$f 없음 — tools/data_converter/nuscenes_fusion_infos.py --split {train,val} 먼저 실행"
done
STAGES=${STAGES:-"s1_train s1_infer_bg s2_train s2_infer s1_wait"}
S1_EVAL_PID=
# 수정(2026-10-19): 무결점 검사 2차 지적 2·7 — run_v2_teacher.sh 와 같은 단계별 GPU1 여유 대기·1단계 평가 생존 확인
wait_gpu() {
    local need=$1 what=$2 free
    while : ; do
        free=$(( $(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.free --format=csv,noheader,nounits | head -1) / 1024 ))
        [ "$free" -ge "$need" ] && { log "$what: GPU$CUDA_VISIBLE_DEVICES 여유 ${free} GiB ≥ ${need} GiB → 시작"; return 0; }
        log "$what: GPU$CUDA_VISIBLE_DEVICES 여유 ${free} GiB < ${need} GiB → 10분 뒤 다시 확인"; sleep 600
    done
}
check_gpu "${MIN_FREE_GB:-0}"

for st in $STAGES; do
    case $st in
        s1_train)
            run_train $CFG/stage1/train.py "results/$S1" ${S1_OPTS:-} || die "$S1 학습 실패" ;;
        s1_infer)
            run_eval $CFG/stage1/test.py "results/$S1/latest.pth" "evaluation/$S1" || die "$S1 평가 실패" ;;
        s1_infer_bg)
            wait_gpu "${WAIT_EVAL_GB:-20}" "1단계 평가"
            ( run_eval $CFG/stage1/test.py "results/$S1/latest.pth" "evaluation/$S1" ) \
                > "results/$S1/eval_stage1_bg.log" 2>&1 &
            S1_EVAL_PID=$!; log "1단계 평가를 뒤에서 시작(PID $S1_EVAL_PID, 로그 results/$S1/eval_stage1_bg.log)"; sleep 600
            kill -0 "$S1_EVAL_PID" 2>/dev/null || [ -f "evaluation/$S1/metrics_summary.json" ] || die "$S1 평가가 시작 직후 끝남(로그 results/$S1/eval_stage1_bg.log)" ;;
        s1_wait)
            if [ -n "$S1_EVAL_PID" ]; then wait "$S1_EVAL_PID" || die "$S1 평가 실패(로그 results/$S1/eval_stage1_bg.log)"; fi
            [ -f "evaluation/$S1/metrics_summary.json" ] || die "$S1 평가 지표가 없다" ;;
        s2_train)
            wait_gpu "${WAIT_S2_GB:-40}" "2단계 학습"
            [ -f "results/$S1/latest.pth" ] || [ -f "results/$S2/latest.pth" ] \
                || die "1단계 체크포인트(results/$S1/latest.pth)가 없다 — 2단계 load_from 대상."
            [ -n "$S1_EVAL_PID" ] || [ -f "evaluation/$S1/metrics_summary.json" ] \
                || die "1단계 평가 지표(evaluation/$S1/metrics_summary.json)가 없다 — 1단계 평가를 먼저 끝낸다."
            run_train $CFG/stage2/train.py "results/$S2" ${S2_OPTS:-} || die "$S2 학습 실패" ;;
        s2_infer)
            wait_gpu "${WAIT_EVAL_GB:-20}" "2단계 평가"
            run_eval $CFG/stage2/test.py "results/$S2/latest.pth" "evaluation/$S2" || die "$S2 평가 실패"
            log "계획 평가(nuScenes L2 / 충돌, SparseDrive 프로토콜)"
            $PY tools/eval_nusc_planning.py $CFG/stage2/test.py "evaluation/$S2/results.pkl" \
                --out "evaluation/$S2/planning_nusc.json" || die "계획 평가 실패" ;;
        *) die "알 수 없는 단계: $st" ;;
    esac
done
log "run_token_sensor($M) 완료: $STAGES"
