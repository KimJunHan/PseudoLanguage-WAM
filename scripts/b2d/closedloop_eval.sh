#!/bin/bash
# 수정(2026-10-15): Bench2Drive 폐쇄루프(CARLA) 평가 진입점 — bench2drive/leaderboard/scripts/run_evaluation_b2d_laq.sh 를 GPU1 으로 부른다.
#   전제: CARLA 0.9.15 서버(포트 30000+200*i)가 떠 있고 carla 클라이언트(cp310)가 설치돼 있어야 한다(스크립트가 점검·중단).
#   첫 실행은 1개 route 분할(TASK_LIST=0)만. 전체: TASK_LIST="0 1 ... 15" GPU_RANK_LIST="1 1 ... 1".
#   집계: python tools/eval_b2d_laq_closedloop.py evaluation/hipad_b2d_laq_stage2 --write-merged
#   ⚠ 폐쇄루프 평가 기동은 사용자 승인 사항(CLAUDE.md).
source "$(dirname "$0")/../common.sh"
check_gpu 0
export GPU_RANK_LIST=${GPU_RANK_LIST:-$CUDA_VISIBLE_DEVICES}
export TASK_LIST=${TASK_LIST:-0}
bash bench2drive/leaderboard/scripts/run_evaluation_b2d_laq.sh
