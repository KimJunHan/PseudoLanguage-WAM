#!/bin/bash
# 수정(2026-10-19): 교사 캐시(laq_cache 7 폴더) LaQ v2 1·2단계 학습·평가 — run_v2.sh 와 같고 config·run 이름만 v2_teacher. 사용자 결정: ⑤-0 사전 점검 없이 ④ 뒤 곧바로 시작.
# 수정(2026-10-15): 실험 C "LaQ 교정 레시피"(v2) nuScenes 전체 파이프라인 — 1단계 학습 → 1단계 추론·평가 → 2단계 학습 → 2단계 추론·평가.
#   config  configs/nuscenes/stage{1,2}/{train,test}_v2.py
#   출력    results/hipad_nusc_laq_v2_stage{1,2}/ (학습), evaluation/hipad_nusc_laq_v2_stage{1,2}/ (평가)
#   GPU1 기본(scripts/common.sh: CUDA_VISIBLE_DEVICES 기본 1, GPU0 이 들어 있으면 거부). fp32 전용. 단계 하나라도 실패하면 멈춘다.
#   1단계 평가는 반드시 남긴다(2단계 load_from 전에 1단계 수치 확보).
#   사용: bash scripts/nuscenes/run_v2.sh            (전 단계)
#         STAGES="s2_train s2_infer" bash scripts/nuscenes/run_v2.sh   (일부 단계만)
#   ⚠ 실질 학습 기동은 사용자 승인 사항(CLAUDE.md).
source "$(dirname "$0")/../common.sh"
set -e
S1=hipad_nusc_laq_v2_teacher_stage1
S2=hipad_nusc_laq_v2_teacher_stage2
# 수정(2026-10-19): 사용자 지시 "성능 하락 없이 시간 단축" — 1단계 평가를 2단계 학습과 동시에(메모: 10-14 사용자 허용). 결과는 같고 약 2시간 단축.
#   s1_infer_bg = 1단계 평가를 뒤에서 시작(1단계 수치는 반드시 남김) → s2_train 과 겹침 → 끝에서 s1_wait 로 성공을 확인.
STAGES=${STAGES:-"s1_train s1_infer_bg s2_train s2_infer s1_wait"}
S1_EVAL_PID=
# 수정(2026-10-19): 무결점 검사 2차 지적 2·7 — 단계마다 GPU1 여유를 다시 확인(부족하면 멈추지 않고 기다림, GiB 단위).
#   필요량: 2단계 학습 WAIT_S2_GB(기본 40), 평가 WAIT_EVAL_GB(기본 20 — cudnn 자동 선택 순간 최대 약 17 GiB). 90 GB 상한 안에서 다른 런과 공유.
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
            # 수정(2026-10-15): S1_OPTS — 실측(①② bench) 후 확정한 실행 옵션(--cfg-options ...)을 config 수정 없이 넘기는 통로. 1단계 시작 전에 확정(도중 변경 금지).
            run_train configs/nuscenes/v2_teacher/stage1/train.py "results/$S1" ${S1_OPTS:-} || die "v2 1단계 학습 실패" ;;
        s1_infer)
            run_eval configs/nuscenes/v2_teacher/stage1/test.py "results/$S1/latest.pth" "evaluation/$S1" || die "v2 1단계 평가 실패" ;;
        s1_infer_bg)
            wait_gpu "${WAIT_EVAL_GB:-20}" "1단계 평가"
            ( run_eval configs/nuscenes/v2_teacher/stage1/test.py "results/$S1/latest.pth" "evaluation/$S1" ) \
                > "results/$S1/eval_stage1_bg.log" 2>&1 &
            S1_EVAL_PID=$!; log "1단계 평가를 뒤에서 시작(PID $S1_EVAL_PID, 로그 results/$S1/eval_stage1_bg.log)"; sleep 600
            # 수정(2026-10-19): 무결점 검사 2차 지적 7 — 평가가 곧바로 죽었으면 며칠 뒤가 아니라 지금 멈춘다
            kill -0 "$S1_EVAL_PID" 2>/dev/null || [ -f "evaluation/$S1/metrics_summary.json" ] \
                || die "1단계 평가가 시작 직후 끝났는데 지표가 없다(로그 results/$S1/eval_stage1_bg.log)" ;;
        s1_wait)
            if [ -n "$S1_EVAL_PID" ]; then wait "$S1_EVAL_PID" || die "v2 1단계 평가 실패(로그 results/$S1/eval_stage1_bg.log)"; fi
            [ -f "evaluation/$S1/metrics_summary.json" ] || die "v2 1단계 평가 지표가 없다" ;;
        s2_train)
            [ -f "results/$S1/latest.pth" ] || [ -f "results/$S2/latest.pth" ] \
                || die "v2 1단계 체크포인트(results/$S1/latest.pth)가 없다 — 2단계 load_from 대상."
            # 수정(2026-10-15): 검토 위험 — results.pkl 은 지표 계산 전에 저장되므로 지표 파일(metrics_summary.json)로 관문을 확인한다.
            [ -n "$S1_EVAL_PID" ] || [ -f "evaluation/$S1/metrics_summary.json" ] || die "v2 1단계 평가 지표(evaluation/$S1/metrics_summary.json)가 없다 — 1단계 평가를 먼저 끝낸다."
            wait_gpu "${WAIT_S2_GB:-40}" "2단계 학습"
            run_train configs/nuscenes/v2_teacher/stage2/train.py "results/$S2" ${S2_OPTS:-} || die "v2 2단계 학습 실패" ;;
        s2_infer)
            wait_gpu "${WAIT_EVAL_GB:-20}" "2단계 평가"
            run_eval configs/nuscenes/v2_teacher/stage2/test.py "results/$S2/latest.pth" "evaluation/$S2" || die "2단계 추론/평가 실패"
            log "계획 평가(nuScenes L2 / 충돌, SparseDrive 프로토콜)"
            $PY tools/eval_nusc_planning.py configs/nuscenes/v2_teacher/stage2/test.py "evaluation/$S2/results.pkl" \
                --out "evaluation/$S2/planning_nusc.json" || die "계획 평가 실패" ;;
        *) die "알 수 없는 단계: $st" ;;
    esac
done
log "run_v2 완료: $STAGES"
