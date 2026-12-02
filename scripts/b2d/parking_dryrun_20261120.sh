#!/bin/bash
# 수정(2026-11-20): 새 파일 — 자차 평행 주차 시나리오(ParkingEnter) 폐쇄루프 건식 실행: 교사 서버 판 실행기(run_eval_b2d_laq_teacher_server_20261118.sh)에
#   주차 래퍼 에이전트(team_code/hipad_b2d_parking_agent.py)와 주차 경로 1개(results/b2d_parking_20261120/parking_route90001.xml)를 넣어 돈다.
#   ⚠ 폐쇄루프 CARLA 기동은 사용자 승인 사항(CLAUDE.md). DRYRUN=1 이면 CARLA·GPU 를 쓰지 않고 점검만 한다.
#   GPU2(B2D 전용, MCMC SFT 와 공유 — 11-19 건식 실행과 같은 방식). 결과: results/b2d_parking_20261120/<RUN_NAME>/...
R=/home1/irteam/data-vol1/src/HiP-AD_refactor
cd $R || exit 1
export ROUTE_SET=${ROUTE_SET:-$R/results/b2d_parking_20261120/parking_route90001.xml}
export TEAM_AGENT=${TEAM_AGENT:-$R/bench2drive/leaderboard/team_code/hipad_b2d_parking_agent.py}
export PARKING_BASE_AGENT=${PARKING_BASE_AGENT:-hipad_b2d_laq_teacher_agent}
export RUN_NAME=${RUN_NAME:-b2d_parking_dryrun_20261120}
export OUT_ROOT=${OUT_ROOT:-$R/results/b2d_parking_20261120}
export GPU=${GPU:-2}
export LAQ_TEACHER_FOLD=${LAQ_TEACHER_FOLD:-A}
export ROUTE_TIMEOUT_EXTRA_S=${ROUTE_TIMEOUT_EXTRA_S:-0}
export HIPAD_PV_LIST_COPY=${HIPAD_PV_LIST_COPY:-1}   # 수정(2026-11-20): route_scenario 가 parked_vehicles 전역 목록을 고갈시키지 않게 복사본 사용(주차 평가 전용)
exec bash $R/bench2drive/leaderboard/scripts/run_eval_b2d_laq_teacher_server_20261118.sh "$@"
