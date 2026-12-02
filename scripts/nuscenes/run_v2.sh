#!/bin/bash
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
S1=hipad_nusc_laq_v2_stage1
S2=hipad_nusc_laq_v2_stage2
STAGES=${STAGES:-"s1_train s1_infer s2_train s2_infer"}
check_gpu "${MIN_FREE_GB:-0}"

for st in $STAGES; do
    case $st in
        s1_train)
            # 수정(2026-10-15): S1_OPTS — 실측(①② bench) 후 확정한 실행 옵션(--cfg-options ...)을 config 수정 없이 넘기는 통로. 1단계 시작 전에 확정(도중 변경 금지).
            run_train configs/nuscenes/stage1/train_v2.py "results/$S1" ${S1_OPTS:-} || die "v2 1단계 학습 실패" ;;
        s1_infer)
            run_eval configs/nuscenes/stage1/test_v2.py "results/$S1/latest.pth" "evaluation/$S1" || die "v2 1단계 평가 실패" ;;
        s2_train)
            [ -f "results/$S1/latest.pth" ] || [ -f "results/$S2/latest.pth" ] \
                || die "v2 1단계 체크포인트(results/$S1/latest.pth)가 없다 — 2단계 load_from 대상."
            # 수정(2026-10-15): 검토 위험 — results.pkl 은 지표 계산 전에 저장되므로 지표 파일(metrics_summary.json)로 관문을 확인한다.
            [ -f "evaluation/$S1/metrics_summary.json" ] || die "v2 1단계 평가 지표(evaluation/$S1/metrics_summary.json)가 없다 — 1단계 평가를 먼저 끝낸다."
            run_train configs/nuscenes/stage2/train_v2.py "results/$S2" ${S2_OPTS:-} || die "v2 2단계 학습 실패" ;;
        s2_infer)
            run_eval configs/nuscenes/stage2/test_v2.py "results/$S2/latest.pth" "evaluation/$S2" || die "2단계 추론/평가 실패"
            log "계획 평가(nuScenes L2 / 충돌, SparseDrive 프로토콜)"
            $PY tools/eval_nusc_planning.py configs/nuscenes/stage2/test_v2.py "evaluation/$S2/results.pkl" \
                --out "evaluation/$S2/planning_nusc.json" || die "계획 평가 실패" ;;
        *) die "알 수 없는 단계: $st" ;;
    esac
done
log "run_v2 완료: $STAGES"
