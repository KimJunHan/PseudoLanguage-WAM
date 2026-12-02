#!/bin/bash
# 수정(2026-10-15): nuScenes 2단계 추론+평가 — det/track/map/motion(tools/test.py) + 계획(L2·충돌, tools/eval_nusc_planning.py).
#   종전 tools/eval_nusc_stage.sh stage2 + 드라이버의 계획 평가 단계와 같다.
#   VARIANT=nodiff 이면 확산만 끈 비교 모델(configs/archive/nuscenes_v1_20261016/stage2/nodiff_test.py, evaluation/hipad_nusc_laq_stage2_nodiff).
#   사용: [VARIANT=nodiff] bash scripts/nuscenes/stage2_infer.sh [ckpt (기본 results/<run>/latest.pth)] [추가 cfg-options ...]
# 수정(2026-10-16): v1 실험 config 제거 — 이 스크립트는 이미 보고된 v1 체크포인트 재평가(기록 확인) 전용. config 경로를 보관 폴더로 바꿈. v2 평가는 run_v2.sh.
source "$(dirname "$0")/../common.sh"
if [ "${VARIANT:-}" = "nodiff" ]; then
    RUN=hipad_nusc_laq_stage2_nodiff; CFG=configs/archive/nuscenes_v1_20261016/stage2/nodiff_test.py
else
    RUN=hipad_nusc_laq_stage2; CFG=configs/archive/nuscenes_v1_20261016/stage2/test.py
fi
CKPT=${1:-results/$RUN/latest.pth}; shift $(( $# > 0 ? 1 : 0 ))
check_gpu "${MIN_FREE_GB:-0}"
run_eval "$CFG" "$CKPT" "evaluation/$RUN" "$@" || die "추론/평가 실패"
log "계획 평가(nuScenes L2 / 충돌, SparseDrive 프로토콜)"
$PY tools/eval_nusc_planning.py "$CFG" "evaluation/$RUN/results.pkl" --out "evaluation/$RUN/planning_nusc.json" \
    || die "계획 평가 실패"
