#!/bin/bash
# 수정(2026-10-27): 사용자 지시 "1단계 nuScenes 미달 후보 1~3 확인"(+ 교사 게이트 lr ×5) — 20 에폭 비교 1개를 학습→val 평가.
#   사용: CUDA_VISIBLE_DEVICES=1 bash scripts/nuscenes/run_diag_s1_20ep.sh <e0_base|e1_lr|e2_lr_fp16neck|e3_taskffn|e4_gate5>
#   출력: results/diag_s1_20ep_<arm>/, evaluation/diag_s1_20ep_<arm>/. 비교 기준은 E0(같은 20 에폭 일정).
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
A=${1:?arm}
CFG=configs/nuscenes/diag_s1_20ep
[ -f "$CFG/$A.py" ] || die "config 없음: $CFG/$A.py"
check_gpu 0
run_train "$CFG/$A.py" "results/diag_s1_20ep_$A" || die "$A 학습 실패"
run_eval "$CFG/test_$A.py" "results/diag_s1_20ep_$A/latest.pth" "evaluation/diag_s1_20ep_$A" || die "$A 평가 실패"
log "$A 완료"
