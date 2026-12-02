#!/bin/bash
# 수정(2026-11-30): 새 파일 — B2D 에이전트 수정 선택 + 220 실행 대기열(사전 등록 docs/b2d_agent_fix_20261130.md). 사용자 결정 11-30
#   "B2D DS 와 SR 성능 개선이 될 방법으로 개선 진행하자". 실행은 사본으로(cp → *.run_<시각>.sh), 실행기도 시작 때 사본을 만든다.
# [GPU] GPU1·GPU2 만. 줄(lane)마다 GPU 하나, 한 번에 실행 1 개(교사 서버 1 + CARLA 8). 각 실행 전:
#   그 GPU 에 연산 프로세스 0 개(B2D 평가 프로세스 제외 없음 — 실행 사이라 0 이어야 함), CarlaUE4 는 우리 것만.
#   nuScenes 언어+DN 체인(.run_1127_2035.sh)은 GPUS_OK="3 0" 고정·메모리 기준이라 GPU1·2 를 잡지 않는다(11-30 코드 확인).
#   base_dn·지도 정제기 체인은 사용자 결정으로 STOP. splat val 기록 체인은 CarlaUE4 가 떠 있으면 GPU 작업을 안 띄운다.
#   실행 중 남의 연산 프로세스가 내 GPU 에 보이면 실행기가 CARLA 를 즉시 끊고 rc 5(그 줄 중단).
# [보호] STOP($C/STOP) → 실행기 정리 후 끝. VK_ERROR_DEVICE_LOST(rc 4)·남의 프로세스(rc 5)·기타 실패 → 그 줄 중단(자동 재시도 없음).
# [순서] GPU1: 시간 실측(ControlLoss 조각 9020, ac) → base r1 → ac r1 → a r2 / GPU2: (실측 끝난 뒤) a r1 → base r2 → ac r2.
#   두 줄이 끝나면 판정(tools/b2d_control/decide_agent_fix_20261130.py) → 채택 config 가 있으면 GPU1 = 220 폴드 A, GPU2 = 220 폴드 B.
set -u
R=/home1/irteam/data-vol1/src/HiP-AD_refactor
cd "$R" || exit 1
C=$R/results/b2d_agent_fix_20261130
STOP=$C/STOP LOG=$C/queue.log
exec 6>"$C/.queue.lock"; flock -n 6 || { echo "이미 실행 중($C/.queue.lock)"; exit 1; }
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
TS=$(date +%m%d_%H%M)
RUNNER=$R/bench2drive/leaderboard/scripts/run_eval_b2d_laq_teacher_server_fix_20261130.run_$TS.sh
cp "$R/bench2drive/leaderboard/scripts/run_eval_b2d_laq_teacher_server_fix_20261130.sh" "$RUNNER" || exit 1
CKPT=$R/results/b2d_grpo_20261112/runs/full_s0/final_ema.pth      # 220 폴드 A·B 와 같은 GRPO full_s0 EMA
CB=$R/configs/b2d/v2_teacher/stage2/test_e3_nuim.py
CA=$R/configs/b2d/agent_fix/test_e3_nuim_fix_a.py
CAC=$R/configs/b2d/agent_fix/test_e3_nuim_fix_ac.py
XC=$C/train_cuts/cuts_all.xml XT=$C/train_cuts/timing_9020.xml
B220=$R/bench2drive/leaderboard/data/bench2drive220.xml

gpu_clear() {   # 연산 프로세스 0
    local u; u=$(nvidia-smi -i "$1" --query-gpu=uuid --format=csv,noheader | head -1)
    [ "$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null | grep -c "$u")" = 0 ]
}
done_mark() {   # done_mark <run> <xml> <splits>
    local tag; case "$2" in "$B220") tag=b2d220 ;; *) tag=custom_$(basename "$2" .xml) ;; esac
    if [ "$tag" = b2d220 ]; then [ -f "$R/evaluation/$1/b2d220/score_n$3/merged.json" ]; else [ -f "$R/evaluation/$1/$tag/DONE" ]; fi
}
run_one() {   # run_one <gpu> <run> <cfg> <xml> <splits> <parallel> <fold> → rc
    local g=$1 name=$2 cfg=$3 xml=$4 ns=$5 par=$6 fold=$7 w=0
    done_mark "$name" "$xml" "$ns" && { log "[GPU$g] $name 이미 완료 — 넘어감"; return 0; }
    until gpu_clear "$g"; do
        [ -f "$STOP" ] && return 6
        [ $((w % 30)) = 0 ] && log "[GPU$g] 연산 프로세스가 있어 대기($name): $(nvidia-smi -i "$g" --query-compute-apps=pid,process_name --format=csv,noheader | tr '\n' ' ')"
        w=$((w + 1)); sleep 60
    done
    [ -f "$STOP" ] && return 6
    log "[GPU$g] $name 시작(config $(basename "$cfg"), 경로 $(basename "$xml"), 조각 $ns, 동시 $par, 교사 폴드 $fold)"
    GPU=$g B2D_ALLOW_GPU=$g LAQ_TEACHER_FOLD=$fold RUN_NAME=$name CFG=$cfg CKPT=$CKPT ROUTE_SET=$xml NUM_SPLITS=$ns PARALLEL=$par \
        FORCE_220=1 CTRL_DIR=$C bash "$RUNNER" >> "$C/runner_$name.log" 2>&1 < /dev/null 6>&-
    local rc=$?
    log "[GPU$g] $name rc=$rc (로그 $C/runner_$name.log)"
    if [ $rc = 0 ] && ! done_mark "$name" "$xml" "$ns"; then log "[GPU$g] $name rc 0 인데 완료 표식 없음"; return 1; fi
    return $rc
}
eta_note() {
    python3 - "$R/evaluation/b2d_agentfix_timing_9020/custom_timing_9020/ckpt/n1/custom_timing_9020_s0of1.json" <<'EOF' | tee -a "$LOG" > "$C/eta.txt"
import json, sys
r = json.load(open(sys.argv[1]))["_checkpoint"]["records"][0]
s, g, L = r["meta"]["duration_system"], r["meta"]["duration_game"], r["meta"]["route_length"]
print(f"[실측] 조각 9020(ControlLoss, ac) {r['status']} DS {r['scores']['score_composed']:.1f}: 벽시계 {s:.0f} s, 게임 {g:.0f} s, 길이 {L:.0f} m (동시 1 개, 교사 서버 단독)")
EOF
}
lane1() {
    run_one 1 b2d_agentfix_timing_9020 "$CAC" "$XT" 1 1 A || return $?
    eta_note; touch "$C/TIMING_DONE"
    run_one 1 b2d_agentfix_sel_base_r1 "$CB" "$XC" 8 8 A || return $?
    run_one 1 b2d_agentfix_sel_ac_r1 "$CAC" "$XC" 8 8 A || return $?
    run_one 1 b2d_agentfix_sel_a_r2 "$CA" "$XC" 8 8 A || return $?
}
lane2() {
    until [ -f "$C/TIMING_DONE" ]; do [ -f "$STOP" ] && return 6; sleep 60; done
    run_one 2 b2d_agentfix_sel_a_r1 "$CA" "$XC" 8 8 A || return $?
    run_one 2 b2d_agentfix_sel_base_r2 "$CB" "$XC" 8 8 A || return $?
    run_one 2 b2d_agentfix_sel_ac_r2 "$CAC" "$XC" 8 8 A || return $?
}

source /home1/irteam/data-vol1/hipad_env.sh > /dev/null 2>&1 || exit 1
cd "$R"
log "=== B2D 에이전트 수정 대기열 시작(pid $$, 실행기 사본 $RUNNER) — STOP: $STOP ==="
lane1 & P1=$!
lane2 & P2=$!
trap 'log "INT/TERM — 줄 정리"; kill -TERM $P1 $P2 2>/dev/null; wait; exit 130' INT TERM
wait $P1; r1=$?; wait $P2; r2=$?
log "선택 실행 끝: GPU1 줄 rc $r1, GPU2 줄 rc $r2"
[ $r1 = 0 ] && [ $r2 = 0 ] || { log "[중단] 선택 실행 미완료 — 판정·220 안 함"; exit 1; }
python tools/b2d_control/decide_agent_fix_20261130.py >> "$LOG" 2>&1 || { log "[중단] 판정 실패"; exit 1; }
KEPT=$(python -c "import json; v=json.load(open('$C/selection_verdict.json')); print(v['kept'] or '')")
KCFG=$(python -c "import json; v=json.load(open('$C/selection_verdict.json')); print(v['config'] or '')")
if [ -z "$KEPT" ]; then log "판정: 채택 수정 없음 → 220 실행 안 함(사전 등록 규칙)"; exit 0; fi
log "판정: 채택 $KEPT ($KCFG) → 220 폴드 A(GPU1)·B(GPU2)"
run_one 1 "b2d_agentfix_${KEPT}_b2d220_foldA" "$KCFG" "$B220" 16 8 A & Q1=$!
sleep 120
run_one 2 "b2d_agentfix_${KEPT}_b2d220_foldB" "$KCFG" "$B220" 16 8 B & Q2=$!
wait $Q1; q1=$?; wait $Q2; q2=$?
log "=== 220 끝: 폴드 A rc $q1, 폴드 B rc $q2 ==="
