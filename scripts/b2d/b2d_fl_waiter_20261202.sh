#!/bin/bash
# 수정(2026-12-02): 새 파일 — B2D 선택 실행 F'+L 갈래 대기·기동·판정(사전 등록 docs/b2d_fl_selection_20261202.md). 사본으로 실행한다.
#   1) sel_base_r1 재개 실행기(run_resume_1202_0803)가 끝나고 DONE 을 쓸 때까지 기다린다(끊지 않음). DONE 없이 끝나면 기동하지 않고 멈춘다.
#   2) GPU1 연산 프로세스 0(60 s 간격 3 회), GPU0 에 CARLA(graphicsadapter=0) 렌더링 없음 확인.
#   3) 수정 실행기 run_eval_b2d_laq_teacher_server_fix_20261202.sh 의 사본으로 b2d_agentfix_sel_fl_r1 기동(GPU1, 8 조각·동시 8, 교사 폴드 A).
#   4) 실행 중 10 분마다 중간 판정(P18). 'drop' 이면 STOP → 실행기 rc 6. 끝나면 최종 판정.
#   STOP: results/b2d_fl_20261202/STOP (대기 중에도, 실행 중에도 — 실행기는 CTRL_DIR/STOP 을 본다).
R=/home1/irteam/data-vol1/src/HiP-AD_refactor
C=$R/results/b2d_fl_20261202
mkdir -p "$C"; cd "$R" || exit 1
LOG=$C/queue.log STOP=$C/STOP
exec 7>"$C/.waiter.lock"; flock -n 7 || { echo "이미 실행 중($C/.waiter.lock)"; exit 1; }
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
PY=/home1/irteam/data-vol1/anaconda3/envs/hipad_bw/bin/python
BASE_DONE=$R/evaluation/b2d_agentfix_sel_base_r1/custom_cuts_all/DONE
CKPT=$R/results/b2d_grpo_lateral_v2_20261125/runs/full_s0/final_ema.pth
CFG=$R/configs/b2d/agent_fix/test_e3_nuim_fix_a.py
XML=$R/results/b2d_agent_fix_20261130/train_cuts_prio/cuts_all.xml
NAME=b2d_agentfix_sel_fl_r1
OUTDIR=$R/evaluation/$NAME/custom_cuts_all

log "=== F'+L 대기기 시작(pid $$) — 사전 등록 sha256 $(sha256sum $R/docs/b2d_fl_selection_20261202.md | cut -c1-16)…, STOP: $STOP ==="
base_running() { pgrep -f "run_eval_b2d_laq_teacher_server_fix_20261202.run_resume_1202_0803.sh" >/dev/null; }
gpu1_clear() {
    local u; u=$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader | head -1)
    [ "$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null | grep -c "$u")" = 0 ]
}
# 1) base r1 끝 대기
n=0
while true; do
    [ -f "$STOP" ] && { log "[중단] STOP(대기 중) — 기동 안 함"; exit 6; }
    if ! base_running; then
        if [ -f "$BASE_DONE" ]; then log "sel_base_r1 DONE 확인($(cat "$BASE_DONE"))"; break; fi
        log "[중단] sel_base_r1 실행기가 DONE 없이 끝남 — 원 실패 규칙대로 기동하지 않음(확인 필요)"; exit 3
    fi
    n=$((n+1)); [ $((n % 60)) = 0 ] && log "대기: sel_base_r1 진행 중"
    sleep 60
done
# 2) GPU 확인
ok=0
for i in $(seq 1 60); do
    [ -f "$STOP" ] && { log "[중단] STOP — 기동 안 함"; exit 6; }
    if gpu1_clear; then ok=$((ok+1)); else ok=0; fi
    [ $ok -ge 3 ] && break
    sleep 60
done
[ $ok -ge 3 ] || { log "[중단] GPU1 연산 프로세스가 60 분 동안 비지 않음 — 기동 안 함"; exit 5; }
if pgrep -af "CarlaUE4.*-graphicsadapter=0" >/dev/null; then log "[중단] GPU0 에 CARLA 렌더링이 있음 — 기동 안 함"; exit 5; fi
log "GPU1 연산 0(60 s × 3), GPU0 CARLA 없음. GPU0 연산: $(nvidia-smi -i 0 --query-compute-apps=pid,used_memory --format=csv,noheader | tr '\n' ' ')"
# 입력 지문(사전 등록과 대조)
for f in "$CKPT" "$CFG" "$XML" "$R/tools/b2d_rescore_fix_register_20261130.py" "$R/tools/b2d_control/judge_fl_20261202.py" \
         "$R/bench2drive/leaderboard/scripts/run_eval_b2d_laq_teacher_server_fix_20261202.sh"; do
    log "sha256 $(sha256sum "$f" | cut -c1-16)… $f"
done
# 3) 기동
TS=$(date +%m%d_%H%M)
RUNNER=$R/bench2drive/leaderboard/scripts/run_eval_b2d_laq_teacher_server_fix_20261202.run_fl_$TS.sh
cp "$R/bench2drive/leaderboard/scripts/run_eval_b2d_laq_teacher_server_fix_20261202.sh" "$RUNNER" || exit 1
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1
log "기동 $NAME (실행기 $RUNNER, GPU1, 조각 8, 동시 8, 교사 폴드 A, config $(basename $CFG), ckpt 횡 항 v2 EMA)"
GPU=1 B2D_ALLOW_GPU=1 LAQ_TEACHER_FOLD=A RUN_NAME=$NAME CFG=$CFG CKPT=$CKPT ROUTE_SET=$XML NUM_SPLITS=8 PARALLEL=8 \
    FORCE_220=1 CTRL_DIR=$C bash "$RUNNER" >> "$C/runner_$NAME.log" 2>&1 < /dev/null 7>&- &
RP=$!
log "실행기 pid $RP"
# 4) 중간 판정 감시
while kill -0 $RP 2>/dev/null; do
    sleep 600
    if [ ! -f "$C/interim_verdict.json" ]; then
        "$PY" "$R/tools/b2d_control/judge_fl_20261202.py" interim > "$C/interim_last.out" 2>&1; jr=$?
        if [ $jr = 0 ]; then
            v=$("$PY" -c "import json;print(json.load(open('$C/interim_verdict.json'))['verdict'])")
            log "중간 판정(P18): $v — $(grep -E '"delta_ds"|"delta_stall"' "$C/interim_last.out" | tr -d '\n ')"
            [ "$v" = drop ] && { touch "$STOP"; log "[탈락] 사전 등록 규칙대로 STOP — 실행기 rc 6 으로 끝남"; }
        fi
    fi
done
wait $RP; rc=$?
log "실행기 종료 rc=$rc"
if [ -f "$OUTDIR/DONE" ]; then
    "$PY" "$R/tools/b2d_control/judge_fl_20261202.py" final > "$C/final_last.out" 2>&1
    log "최종 판정: $(grep -E '"verdict"|"delta_ds"|"delta_sr"|"col_per_km"' -A2 "$C/final_last.out" | tr -d '\n ' | cut -c1-300)"
else
    log "DONE 없음 — 최종 판정 안 함(rc $rc)"
fi
