#!/bin/bash
# 신규(2026-12-02): 사용자 승인(12-02 18:4x "권장안대로") — B2D splat 모드 선택 폐쇄 루프 48 조각(docs/splat_unify_20261202.md §3). 사본으로 실행.
#   조건: (1) 개방 루프 판정 results/splat_unify_20261202/b2d_judge.json 이 noninferior=true 일 때만(아니면 기동하지 않고 끝).
#         (2) 현재 GPU1 대기열(F'+L 대기기 scripts/b2d/b2d_fl_waiter_20261202.run_* 와 그 실행기, sel_base_r1 재개 실행기)이 모두 끝난 뒤.
#         (3) GPU1 연산 프로세스 0(60 s × 3), GPU0 에 CARLA 렌더링 없음.
#   짝 비교 = b2d_agentfix_sel_base_r1(같은 체크포인트 GRPO full_s0 EMA·같은 48 조각 xml·8 조각·동시 8·교사 폴드 A, 원 디코더).
#   차이는 config(configs/splat_unify/b2d_test_e3_nuim_splat.py)와 에이전트(hipad_b2d_laq_splat_agent_20261202.py) 뿐.
#   STOP: results/splat_unify_20261202/STOP_CL (대기 중·실행 중 모두; 실행기는 CTRL_DIR/STOP 을 본다 → CTRL_DIR=results/splat_unify_20261202/cl).
R=/home1/irteam/data-vol1/src/HiP-AD_refactor
W=$R/results/splat_unify_20261202; C=$W/cl
mkdir -p "$C"; cd "$R" || exit 1
LOG=$C/queue.log
exec 7>"$C/.waiter.lock"; flock -n 7 || { echo "이미 실행 중"; exit 1; }
log() { echo "[$(date '+%F %T')] [B2D splat 폐쇄 루프 대기기] $*" | tee -a "$LOG"; }
stopped() { [ -f "$W/STOP_CL" ] || [ -f "$C/STOP" ]; }
NAME=b2d_splat_select_r1
CKPT=$R/results/b2d_grpo_20261112/runs/full_s0/final_ema.pth
CFG=$R/configs/splat_unify/b2d_test_e3_nuim_splat.py
AGENT=$R/bench2drive/leaderboard/team_code/hipad_b2d_laq_splat_agent_20261202.py
XML=$R/results/b2d_agent_fix_20261130/train_cuts/cuts_all.xml
log "=== 시작(pid $$) ==="
# (1) 개방 루프 판정
until [ -f "$W/b2d_judge.json" ]; do
    stopped && { log "STOP — 끝"; exit 6; }
    grep -qE "중지|실패" "$W/b2d_openloop.log" 2>/dev/null && { log "[중단] 개방 루프 실행 실패 — 기동 안 함"; exit 3; }
    sleep 120
done
ni=$(python3 -c "import json;print(json.load(open('$W/b2d_judge.json'))['noninferior'])")
log "개방 루프 판정 noninferior=$ni"
[ "$ni" = True ] || { log "비열등 아님 → 폐쇄 루프 기동하지 않음(사용자 지시)"; exit 0; }
# (2) GPU1 대기열 끝
busy() { pgrep -f "b2d_fl_waiter_20261202.run_" >/dev/null || pgrep -f "run_eval_b2d_laq_teacher_server_fix_20261202.run_" >/dev/null; }
n=0
while busy; do
    stopped && { log "STOP — 끝"; exit 6; }
    n=$((n+1)); [ $((n % 30)) = 1 ] && log "대기: GPU1 대기열(sel_base_r1 / F'+L) 진행 중"
    sleep 120
done
log "GPU1 대기열 끝 확인"
gpu1_clear() { local u; u=$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader | head -1); [ "$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null | grep -c "$u")" = 0 ]; }
ok=0
for i in $(seq 1 60); do
    stopped && { log "STOP — 끝"; exit 6; }
    if gpu1_clear; then ok=$((ok+1)); else ok=0; fi
    [ $ok -ge 3 ] && break
    sleep 60
done
[ $ok -ge 3 ] || { log "[중단] GPU1 이 60 분 동안 비지 않음 — 기동 안 함"; exit 5; }
pgrep -af "CarlaUE4.*-graphicsadapter=0" >/dev/null && { log "[중단] GPU0 에 CARLA 렌더링 — 기동 안 함"; exit 5; }
for f in "$CKPT" "$CFG" "$AGENT" "$XML" "$R/tools/splat_unify_register_20261202.py" "$R/models/common/splat_rescore_shared.py"; do
    log "sha256 $(sha256sum "$f" | cut -c1-16)… $f"
done
TS=$(date +%m%d_%H%M)
RUNNER=$R/bench2drive/leaderboard/scripts/run_eval_b2d_laq_teacher_server_fix_20261202.run_splat_$TS.sh
cp "$R/bench2drive/leaderboard/scripts/run_eval_b2d_laq_teacher_server_fix_20261202.sh" "$RUNNER" || exit 1
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1
log "기동 $NAME (실행기 $RUNNER, GPU1, 8 조각·동시 8, 교사 폴드 A)"
GPU=1 B2D_ALLOW_GPU=1 LAQ_TEACHER_FOLD=A RUN_NAME=$NAME CFG=$CFG CKPT=$CKPT TEAM_AGENT=$AGENT ROUTE_SET=$XML NUM_SPLITS=8 PARALLEL=8 \
    FORCE_220=1 CTRL_DIR=$C bash "$RUNNER" >> "$C/runner_$NAME.log" 2>&1 < /dev/null 7>&-
log "실행기 종료 rc=$? (결과 evaluation/$NAME, 짝 = evaluation/b2d_agentfix_sel_base_r1)"
