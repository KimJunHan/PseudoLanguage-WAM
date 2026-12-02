#!/bin/bash
# 수정(2026-10-15): NAVSIM 2단계 추론 + navtest EPDMS 채점 + (선택) 리더보드 제출 pickle.
#   (1) hipad_bw env: tools/test.py → evaluation/hipad_navsim_laq_stage2/navsim_pred.pkl ({scene token: (8,3) 국소 포즈})
#   (2) devkit env  : tools/navsim/run_navsim_eval.sh — 1단계 러너 + navsim_laq_agent, navtest 전 장면 valid 강제
#                     필요 환경변수: NAVSIM_DEVKIT_ROOT, OPENSCENE_DATA_ROOT, NUPLAN_MAPS_ROOT, NUPLAN_MAP_VERSION, NAVSIM_EXP_ROOT
#                     NAVSIM_PY_ENV = devkit conda env 의 bin 디렉터리(그 python 으로 실행). 없으면 채점 단계에서 실패한다(건너뛰지 않음).
#   (3) SUBMISSION=1 이면 tools/navsim/navsim_make_submission.py 로 제출 pickle(evaluation/<run>/submission.pkl)도 만든다.
#   사용: [SUBMISSION=1] bash scripts/navsim/stage2_infer.sh [ckpt (기본 results/hipad_navsim_laq_stage2/latest.pth)] [추가 cfg-options ...]
source "$(dirname "$0")/../common.sh"
RUN=hipad_navsim_laq_stage2
OUT=evaluation/$RUN
INFOS=${NAVSIM_TEST_INFOS:-data/infos/navsim_navtest.pkl}
CKPT=${1:-results/$RUN/latest.pth}; shift $(( $# > 0 ? 1 : 0 ))
check_gpu "${MIN_FREE_GB:-0}"
run_eval configs/navsim/stage2/test.py "$CKPT" "$OUT" "$@" || die "추론 실패"
[ -f "$OUT/navsim_pred.pkl" ] || die "$OUT/navsim_pred.pkl 이 없다."
[ -n "${NAVSIM_PY_ENV:-}" ] || die "NAVSIM_PY_ENV(devkit env 의 bin 경로)가 없다 — EPDMS 채점을 하려면 지정할 것. 추론 결과: $OUT/navsim_pred.pkl"
log "EPDMS 채점(devkit env: $NAVSIM_PY_ENV)"
PATH="$NAVSIM_PY_ENV:$PATH" bash tools/navsim/run_navsim_eval.sh "$OUT/navsim_pred.pkl" "$OUT/epdms" "$INFOS" || die "EPDMS 채점 실패"
if [ "${SUBMISSION:-0}" = "1" ]; then
    log "제출 pickle 생성"
    PATH="$NAVSIM_PY_ENV:$PATH" python tools/navsim/navsim_make_submission.py \
        --pred "$OUT/navsim_pred.pkl" --expected-tokens "$INFOS" --out "$OUT/submission.pkl" || die "제출 pickle 생성 실패"
fi
