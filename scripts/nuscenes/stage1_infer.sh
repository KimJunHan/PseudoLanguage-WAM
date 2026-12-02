#!/bin/bash
# 수정(2026-10-15): nuScenes 1단계 추론+평가(Table 4 의 det mAP/NDS · map mAP · track AMOTA). 종전 tools/eval_nusc_stage.sh stage1 과 같다.
#   추적은 재연결 후처리 + raw 병기(config eval_mode.tracking_relink=True). 모션·계획은 2단계에서만.
#   config configs/archive/nuscenes_v1_20261016/stage1/test.py, 결과 evaluation/hipad_nusc_laq_stage1/
#   사용: bash scripts/nuscenes/stage1_infer.sh [ckpt (기본 results/hipad_nusc_laq_stage1/latest.pth)] [추가 cfg-options key=value ...]
# 수정(2026-10-16): v1 실험 config 제거 — 이 스크립트는 이미 보고된 v1 체크포인트 재평가(기록 확인) 전용. config 경로를 보관 폴더로 바꿈. v2 평가는 run_v2.sh.
source "$(dirname "$0")/../common.sh"
RUN=hipad_nusc_laq_stage1
CKPT=${1:-results/$RUN/latest.pth}; shift $(( $# > 0 ? 1 : 0 ))
check_gpu "${MIN_FREE_GB:-0}"
run_eval configs/archive/nuscenes_v1_20261016/stage1/test.py "$CKPT" "evaluation/$RUN" "$@"
