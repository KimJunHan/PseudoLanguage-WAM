#!/bin/bash
# 수정(2026-10-19): 사용자 결정 — GRPO 대신 Hydra-MDP 방식 계획 점수 학습(LaQ v2 2단계 뒤 적용). 새 파일(기존 파일 수정 없음).
# 계획 점수기 전체 파이프라인: train 덤프 → val 덤프 → 하위 점수(train·val, 진행 = 차선 경로) → 점수기 학습(train 만:
#   90/10 장면으로 가중치 선택 → train 전체 재학습) → val 재선택·평가(전/후 표). 수정(2026-10-19): 사용자 결정 1·2·3 반영.
#   입력  2단계 run 이름(RUN). config 는 run 이름으로 정하고(CFG 로 덮어쓰기 가능), 체크포인트 = results/<RUN>/latest.pth(CKPT),
#         원본 평가 결과 = evaluation/<RUN>/results.pkl(RESULTS) — 같은 체크포인트로 평가된 것이어야 한다(덤프가 대조한다).
#   출력  results/<RUN>_plan_scorer/{dump_train,dump_val,subscores_*.npz,scorer/}   evaluation/<RUN>_plan_scorer/(사본 results·전/후 표)
#   GPU1 전용(common.sh 가 GPU0 거부, 덤프 스크립트가 CUDA_VISIBLE_DEVICES=1 단언). 덤프는 재개 가능(샤드 단위, 뱅크 상태 저장).
#   전체 분할만 쓴다(부분 집합 없음). ⚠ GPU 장시간 사용 — 실행은 사용자 승인 사항.
#   사용: bash scripts/nuscenes/run_plan_scorer.sh hipad_nusc_laq_v2_teacher_stage2
#         STAGES="subscores train apply" bash scripts/nuscenes/run_plan_scorer.sh <run>   (일부 단계만)
#         개발용(v1): CKPT=/home1/irteam/data-vol1/src/HiP-AD/results/hipad_nusc_laq_stage2/latest.pth bash scripts/nuscenes/run_plan_scorer.sh hipad_nusc_laq_stage2
source "$(dirname "$0")/../common.sh"
set -e
RUN=${1:?"사용: $0 <2단계 run 이름>"}
case "$RUN" in
    hipad_nusc_laq_v2_teacher_stage2) DEF_CFG=configs/nuscenes/v2_teacher/stage2/test.py ;;
    hipad_nusc_laq_v2_stage2)         DEF_CFG=configs/nuscenes/stage2/test_v2.py ;;
    hipad_nusc_laq_stage2)            DEF_CFG=configs/archive/nuscenes_v1_20261016/stage2/test.py ;;
    *)                                DEF_CFG= ;;
esac
CFG=${CFG:-$DEF_CFG}
[ -n "$CFG" ] || die "run $RUN 의 test config 를 모른다 — CFG=<config> 로 지정"
CKPT=${CKPT:-results/$RUN/latest.pth}
RESULTS=${RESULTS:-evaluation/$RUN/results.pkl}
OUT=results/${RUN}_plan_scorer
EVAL_OUT=evaluation/${RUN}_plan_scorer
WORKERS=${WORKERS:-8}
CPU_WORKERS=${CPU_WORKERS:-16}
TAU=${TAU:-0.5}
STAGES=${STAGES:-"dump_train dump_val subscores train apply"}
[ -f "$CFG" ] || die "config 없음: $CFG"
[ -f "$CKPT" ] || die "체크포인트 없음: $CKPT"
[ -f "$RESULTS" ] || die "원본 평가 결과 없음: $RESULTS (먼저 2단계 평가를 돌린다)"
mkdir -p "$OUT" "$EVAL_OUT"
exec 8>"$OUT/.pipeline.lock"; flock -n 8 || die "$OUT 파이프라인이 이미 실행 중"
check_gpu "${MIN_FREE_GB:-0}"
log "plan scorer: RUN=$RUN CFG=$CFG CKPT=$CKPT RESULTS=$RESULTS STAGES=[$STAGES]"

for st in $STAGES; do
    case $st in
        dump_train)
            $PY tools/plan_scorer/dump_plan_feats.py "$CFG" "$CKPT" --split train --out "$OUT/dump_train" --workers "$WORKERS" \
                2>&1 | tee -a "$OUT/dump_train.log"; [ "${PIPESTATUS[0]}" -eq 0 ] || die "train 덤프 실패" ;;
        dump_val)
            # val 덤프는 원본 평가 results.pkl 과 표본마다 대조한다(평가 재현 확인 — 다르면 중단)
            $PY tools/plan_scorer/dump_plan_feats.py "$CFG" "$CKPT" --split val --out "$OUT/dump_val" --workers "$WORKERS" \
                --results "$RESULTS" 2>&1 | tee -a "$OUT/dump_val.log"; [ "${PIPESTATUS[0]}" -eq 0 ] || die "val 덤프 실패" ;;
        subscores)
            for sp in train val; do
                CUDA_VISIBLE_DEVICES="" $PY tools/plan_scorer/subscores.py --dump "$OUT/dump_$sp" --out "$OUT/subscores_$sp.npz" \
                    --tau "$TAU" --workers "$CPU_WORKERS" --verify_evaluator --progress lane 2>&1 | tee "$OUT/subscores_$sp.log"
                [ "${PIPESTATUS[0]}" -eq 0 ] || die "$sp 하위 점수 실패"
            done ;;
        train)
            # 수정(2026-10-19, 사용자 결정 1·3): 90/10(train 장면) 으로 가중치 선택(보류 L2 최소, 충돌은 보고만) → train 전체 재학습 = 최종 scorer.pt
            CUDA_VISIBLE_DEVICES="" $PY tools/plan_scorer/train_scorer.py --dump "$OUT/dump_train" --subscores "$OUT/subscores_train.npz" \
                --out "$OUT/scorer" --final_fit full 2>&1 | tee "$OUT/train_scorer.log"; [ "${PIPESTATUS[0]}" -eq 0 ] || die "점수기 학습 실패" ;;
        apply)
            CUDA_VISIBLE_DEVICES="" $PY tools/plan_scorer/apply_and_eval.py --config "$CFG" --val_dump "$OUT/dump_val" \
                --scorer "$OUT/scorer/scorer.pt" --results "$RESULTS" --out_dir "$EVAL_OUT" \
                --val_subscores "$OUT/subscores_val.npz" 2>&1 | tee "$EVAL_OUT/apply_and_eval.log"
            [ "${PIPESTATUS[0]}" -eq 0 ] || die "적용·평가 실패" ;;
        *) die "알 수 없는 단계: $st" ;;
    esac
done
log "plan scorer 완료: $EVAL_OUT/before_after.md"
