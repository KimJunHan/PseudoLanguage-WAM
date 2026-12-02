#!/bin/bash
# 수정(2026-11-30 18:5x): 새 파일 — B2D 에이전트 수정 대기열의 GPU1 단독 후속(사용자 결정 11-30 "nuScenes 개선 다른 방향을 GPU 2번에서 진행" → GPU2 를 nuScenes 로 옮김).
#   실행 중인 원 대기열(scripts/b2d/b2d_agent_fix_queue_20261130.run_1130_1639.sh, pid 389088)은 편집하지 않았다. 그 대기열의 GPU2 줄(lane2 하위 셸)만
#   아무 실행도 시작하기 전(TIMING_DONE 대기 중)에 종료했다 → 원 대기열은 GPU1 줄(실측 → base r1 → ac r1 → a r2)을 끝낸 뒤 "선택 실행 미완료"로 판정·220 없이 끝난다.
#   이 스크립트가 그 뒤를 잇는다: 원 대기열 종료 대기 → GPU1 줄 4 실행 완료 표식 확인 → 원 GPU2 줄의 3 실행(a r1 → base r2 → ac r2)을 GPU1 에서
#   → 같은 판정(tools/b2d_control/decide_agent_fix_20261130.py) → 채택 config 가 있으면 220 폴드 A → 폴드 B 를 GPU1 에서 차례로.
#   실행 이름·config·경로·조각 수·동시 수·교사 폴드·실행기·판정 규칙은 원 대기열과 같다(바뀐 것은 GPU 번호와 순차 실행뿐). 기록: docs/b2d_agent_fix_20261130.md §7.
#   실행은 사본으로(cp → *.run_<시각>.sh).
set -u
R=/home1/irteam/data-vol1/src/HiP-AD_refactor
cd "$R" || exit 1
C=$R/results/b2d_agent_fix_20261130
STOP=$C/STOP LOG=$C/queue.log
ORIG_PID=${ORIG_PID:-389088}
log() { echo "[$(date '+%F %T')] [후속 GPU1] $*" | tee -a "$LOG"; }

# 원 대기열이 끝날 때까지 기다린 뒤 같은 잠금을 잡는다(동시에 두 대기열이 돌지 않게).
log "=== 후속 대기열 시작(pid $$) — 원 대기열 pid $ORIG_PID 종료 대기, STOP: $STOP ==="
while kill -0 "$ORIG_PID" 2>/dev/null; do [ -f "$STOP" ] && { log "STOP — 종료"; exit 6; }; sleep 60; done
exec 6>"$C/.queue.lock"; flock -n 6 || { log "잠금($C/.queue.lock)을 잡지 못함 — 종료"; exit 1; }
log "원 대기열 종료 확인, 잠금 획득"

TS=$(date +%m%d_%H%M)
RUNNER=$R/bench2drive/leaderboard/scripts/run_eval_b2d_laq_teacher_server_fix_20261130.run_$TS.sh
cp "$R/bench2drive/leaderboard/scripts/run_eval_b2d_laq_teacher_server_fix_20261130.sh" "$RUNNER" || exit 1
CKPT=$R/results/b2d_grpo_20261112/runs/full_s0/final_ema.pth
CB=$R/configs/b2d/v2_teacher/stage2/test_e3_nuim.py
CA=$R/configs/b2d/agent_fix/test_e3_nuim_fix_a.py
CAC=$R/configs/b2d/agent_fix/test_e3_nuim_fix_ac.py
XC=$C/train_cuts/cuts_all.xml XT=$C/train_cuts/timing_9020.xml
B220=$R/bench2drive/leaderboard/data/bench2drive220.xml

gpu_clear() {
    local u; u=$(nvidia-smi -i "$1" --query-gpu=uuid --format=csv,noheader | head -1)
    [ "$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null | grep -c "$u")" = 0 ]
}
done_mark() {
    local tag; case "$2" in "$B220") tag=b2d220 ;; *) tag=custom_$(basename "$2" .xml) ;; esac
    if [ "$tag" = b2d220 ]; then [ -f "$R/evaluation/$1/b2d220/score_n$3/merged.json" ]; else [ -f "$R/evaluation/$1/$tag/DONE" ]; fi
}
run_one() {   # 원 대기열 run_one 과 같음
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

source /home1/irteam/data-vol1/hipad_env.sh > /dev/null 2>&1 || exit 1
cd "$R"
# 원 GPU1 줄이 모두 끝났는지(실패했으면 원 대기열 규칙대로 판정·220 하지 않음)
for nm in b2d_agentfix_timing_9020:$XT:1 b2d_agentfix_sel_base_r1:$XC:8 b2d_agentfix_sel_ac_r1:$XC:8 b2d_agentfix_sel_a_r2:$XC:8; do
    IFS=: read -r n x s <<< "$nm"
    done_mark "$n" "$x" "$s" || { log "[중단] 원 GPU1 줄 실행 $n 완료 표식 없음 — 원 대기열 규칙대로 판정·220 안 함"; exit 1; }
done
log "원 GPU1 줄 4 실행 완료 확인 → 원 GPU2 줄 3 실행을 GPU1 에서(실행기 사본 $RUNNER)"
run_one 1 b2d_agentfix_sel_a_r1 "$CA" "$XC" 8 8 A || { log "[중단] a r1 실패"; exit 1; }
run_one 1 b2d_agentfix_sel_base_r2 "$CB" "$XC" 8 8 A || { log "[중단] base r2 실패"; exit 1; }
run_one 1 b2d_agentfix_sel_ac_r2 "$CAC" "$XC" 8 8 A || { log "[중단] ac r2 실패"; exit 1; }
log "선택 실행 6 개 모두 끝"
python tools/b2d_control/decide_agent_fix_20261130.py >> "$LOG" 2>&1 || { log "[중단] 판정 실패"; exit 1; }
KEPT=$(python -c "import json; v=json.load(open('$C/selection_verdict.json')); print(v['kept'] or '')")
KCFG=$(python -c "import json; v=json.load(open('$C/selection_verdict.json')); print(v['config'] or '')")
if [ -z "$KEPT" ]; then log "판정: 채택 수정 없음 → 220 실행 안 함(사전 등록 규칙)"; exit 0; fi
log "판정: 채택 $KEPT ($KCFG) → 220 폴드 A → 폴드 B (둘 다 GPU1, 차례로)"
run_one 1 "b2d_agentfix_${KEPT}_b2d220_foldA" "$KCFG" "$B220" 16 8 A; q1=$?
[ -f "$STOP" ] && { log "STOP — 폴드 B 안 함"; exit 6; }
run_one 1 "b2d_agentfix_${KEPT}_b2d220_foldB" "$KCFG" "$B220" 16 8 B; q2=$?
log "=== 220 끝: 폴드 A rc $q1, 폴드 B rc $q2 ==="
