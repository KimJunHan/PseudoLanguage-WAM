#!/bin/bash
# 수정(2026-12-01): 새 파일 — 두 줄 대기열(scripts/b2d/b2d_agent_fix_twolane_20261201.py) 기동기. 실행은 사본으로(.run_<시각>.py), 세션이 끊겨도 살게 setsid nohup.
#   사용자 결정 12-01: GPU3 를 MeanFlow 관문 뒤 B2D 둘째 줄로. 220 하네스 개선은 220 단계부터(스모크 통과 시). 중간 판정 §7.3.
#   기동 전 점검: 같은 대기열이 이미 돌면 거부, 대상 파일·도구 존재, 상태 출력(--status). 전체 STOP: results/b2d_agent_fix_20261130/twolane/STOP
set -u
R=/home1/irteam/data-vol1/src/HiP-AD_refactor
C=$R/results/b2d_agent_fix_20261130
PY=/home1/irteam/data-vol1/anaconda3/envs/hipad_bw/bin/python
cd "$R" || exit 1
pgrep -f "b2d_agent_fix_twolane_20261201.run_" > /dev/null && { echo "이미 실행 중: $(pgrep -af b2d_agent_fix_twolane_20261201.run_)"; exit 1; }
for f in scripts/b2d/b2d_agent_fix_twolane_20261201.py tools/b2d_control/interim_check_20261201.py tools/b2d_control/decide_agent_fix_v2_20261201.py \
         bench2drive/leaderboard/scripts/run_eval_b2d_laq_teacher_server_fix_20261130.sh bench2drive/leaderboard/scripts/run_eval_b2d_laq_teacher_server_fix_220fast_20261201.sh \
         scripts/b2d/smoke_220fast_20261201.sh results/b2d_agent_fix_20261130/train_cuts_prio/cuts_all.xml \
         results/b2d_agent_fix_20261130/b2d220_interleaved/bench2drive220_interleaved_20261201.xml results/b2d_agent_fix_20261130/interim_orders_20261201.json; do
    [ -f "$f" ] || { echo "없음: $f"; exit 1; }
done
TS=$(date +%m%d_%H%M)
RUNPY=$R/scripts/b2d/b2d_agent_fix_twolane_20261201.run_$TS.py
cp "$R/scripts/b2d/b2d_agent_fix_twolane_20261201.py" "$RUNPY" || exit 1
"$PY" "$RUNPY" --status || exit 1
setsid nohup "$PY" "$RUNPY" > "$C/twolane_stdout_$TS.log" 2>&1 < /dev/null &
echo "두 줄 대기열 기동 pid $! (사본 $RUNPY, 표준출력 $C/twolane_stdout_$TS.log, 로그 $C/queue.log 의 [두 줄])"
