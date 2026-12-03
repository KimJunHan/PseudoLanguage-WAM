#!/bin/bash
# 수정(2026-12-03): 새 파일 — T24 다섯 갈래 대기·순차 기동(사전 등록 docs/b2d_improve_prereg_20261203.md §4, 사용자 승인 12-03 16:4x). 사본으로 실행한다.
#   1) F+L 대기기(b2d_fl_waiter …run_1202_1607.sh)가 끝날 때까지 기다린다(끊지 않음).
#   2) 기준 선택: results/b2d_fl_20261202/final_verdict.json verdict=adopt → fix_a 계열 config + 횡 항 v2 EMA,
#      reject 또는 interim_verdict=drop → 원 config 계열 + GRPO full_s0 EMA. 둘 다 없으면(기반시설 실패 등) 멈추고 사람 판단.
#   3) GPU1 연산 0(60 s × 3), GPU0 CARLA 없음 확인 → 갈래마다 수정 실행기 사본으로 순차 기동(GPU1, 조각 8, 동시 8, 교사 폴드 A).
#      순서: base(L1 끔, trace 디코더) → s1(S1L1 디코더, L1 끔 = S1 과 비트 동일) → s1l1(L1 켬) → l1tG.
#      수정(2026-12-03 18시): 사용자 결정 — 교사 섞기·끔 갈래 없음 → l1tO 제외.
#   4) 끝나면 judge_t24 1 회. STOP: results/b2d_improve_20261203/t24/STOP. 갈래 실패(DONE 없음)면 다음 갈래로 가지 않고 멈춘다.
#   12-08 24:00 이 지나면 새 갈래를 기동하지 않는다(승인 일정).
R=/home1/irteam/data-vol1/src/HiP-AD_refactor
C=$R/results/b2d_improve_20261203/t24
cd "$R" || exit 1
LOG=$C/queue.log STOP=$C/STOP
exec 7>"$C/.queue.lock"; flock -n 7 || { echo "이미 실행 중"; exit 1; }
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
PY=/home1/irteam/data-vol1/anaconda3/envs/hipad_bw/bin/python
XML=$C/cuts_t24.xml
FLC=$R/results/b2d_fl_20261202
DEADLINE=$(date -d "2026-12-09 00:00" +%s)
DRY=${T24_DRYRUN:-0}
log "=== T24 대기열 시작(pid $$, DRY=$DRY) — 사전 등록 sha256 $(sha256sum $R/docs/b2d_improve_prereg_20261203.md | cut -c1-16)…"
# 1) F+L 끝 대기
if [ "$DRY" = 0 ]; then
    while pgrep -f "b2d_fl_waiter_20261202.run_1202_1607.sh" >/dev/null; do
        [ -f "$STOP" ] && { log "[중단] STOP(대기 중)"; exit 6; }
        sleep 300
    done
fi
# 2) 기준 선택
V=$("$PY" - <<PYEOF
import json, os
f = "$FLC/final_verdict.json"; i = "$FLC/interim_verdict.json"
if os.path.exists(f): print(json.load(open(f))["verdict"])
elif os.path.exists(i) and json.load(open(i))["verdict"] == "drop": print("reject")
else: print("none")
PYEOF
)
[ "$DRY" = 1 ] && V=${T24_FAKE_VERDICT:-reject}
case "$V" in
    adopt)  CB=$R/configs/b2d/improve_20261203/test_fl_trace.py; CS=$R/configs/b2d/improve_20261203/test_fl_s1l1.py
            CKPT=$R/results/b2d_grpo_lateral_v2_20261125/runs/full_s0/final_ema.pth ;;
    reject) CB=$R/configs/b2d/improve_20261203/test_orig_trace.py; CS=$R/configs/b2d/improve_20261203/test_orig_s1l1.py
            CKPT=$R/results/b2d_grpo_20261112/runs/full_s0/final_ema.pth ;;
    *) log "[중단] F+L 판정 없음(verdict=$V) — 사람 판단 필요"; exit 3 ;;
esac
log "F+L 판정 $V → 기준 config $(basename $CB), S1L1 config $(basename $CS), ckpt $CKPT"
[ -f "$R/results/b2d_improve_20261203/l1t/TRAIN_DONE" ] || log "[경고] L1-T 학습 미완 — l1t 갈래 전에 다시 확인"
gpu1_clear() {
    local u; u=$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader | head -1)
    [ "$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null | grep -c "$u")" = 0 ]
}
for f in "$CB" "$CS" "$CKPT" "$XML" $R/tools/b2d_improve/*.py \
         $R/bench2drive/leaderboard/team_code/hipad_b2d_laq_teacher_l1_agent_20261203.py \
         $R/bench2drive/leaderboard/scripts/run_eval_b2d_laq_teacher_server_fix_20261202.sh; do
    log "sha256 $(sha256sum "$f" | cut -c1-16)… $f"
done
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1
AGENT=$R/bench2drive/leaderboard/team_code/hipad_b2d_laq_teacher_l1_agent_20261203.py
L1TD=$R/results/b2d_improve_20261203/l1t
for ARM in ${T24_ARMS:-base s1 s1l1 l1tG}; do   # 수정(2026-12-03 18시): 사용자 결정 — 교사 끔(l1tO) 갈래 제외
    [ -f "$STOP" ] && { log "[중단] STOP"; exit 6; }
    NAME=b2d_t24_${ARM}_r1; OUTD=$R/evaluation/$NAME/custom_cuts_t24
    [ -f "$OUTD/DONE" ] && { log "$NAME 이미 DONE — 넘어감"; continue; }
    [ "$DRY" = 0 ] && [ "$(date +%s)" -ge "$DEADLINE" ] && { log "[중단] 12-08 일정 초과 — $NAME 기동 안 함"; exit 7; }
    case $ARM in
        base) CFG=$CB; ENVS="L1_ENABLE=0" ;;
        s1)   CFG=$CS; ENVS="L1_ENABLE=0" ;;
        s1l1) CFG=$CS; ENVS="L1_ENABLE=1" ;;
        l1tG) CFG=$CS; ENVS="L1_ENABLE=1 L1T_DIR=$L1TD L1T_ARM=G L1T_SEED=0" ;;
        l1tO) CFG=$CS; ENVS="L1_ENABLE=1 L1T_DIR=$L1TD L1T_ARM=O L1T_SEED=0" ;;
    esac
    case $ARM in l1t*) [ -f "$L1TD/TRAIN_DONE" ] || { log "[중단] L1-T 학습 미완"; exit 3; } ;; esac
    if [ "$DRY" = 0 ]; then
        ok=0
        for i in $(seq 1 60); do
            if gpu1_clear; then ok=$((ok+1)); else ok=0; fi
            [ $ok -ge 3 ] && break; sleep 60
        done
        [ $ok -ge 3 ] || { log "[중단] GPU1 이 60 분 동안 비지 않음"; exit 5; }
        pgrep -af "CarlaUE4.*-graphicsadapter=0" >/dev/null && { log "[중단] GPU0 에 CARLA"; exit 5; }
    fi
    TS=$(date +%m%d_%H%M)
    RUNNER=$R/bench2drive/leaderboard/scripts/run_eval_b2d_laq_teacher_server_fix_20261202.run_t24_${ARM}_$TS.sh
    cp "$R/bench2drive/leaderboard/scripts/run_eval_b2d_laq_teacher_server_fix_20261202.sh" "$RUNNER" || exit 1
    log "기동 $NAME (config $(basename $CFG), $ENVS, 실행기 $(basename $RUNNER), DRYRUN=$DRY)"
    env $ENVS GPU=1 B2D_ALLOW_GPU=1 LAQ_TEACHER_FOLD=A RUN_NAME=$NAME CFG=$CFG CKPT=$CKPT ROUTE_SET=$XML NUM_SPLITS=8 PARALLEL=8 \
        FORCE_220=1 CTRL_DIR=$C TEAM_AGENT=$AGENT DRYRUN=$DRY bash "$RUNNER" >> "$C/runner_$NAME.log" 2>&1 < /dev/null 7>&-
    rc=$?
    log "$NAME 종료 rc=$rc"
    [ "$DRY" = 1 ] && continue
    [ -f "$OUTD/DONE" ] || { log "[중단] $NAME DONE 없음(rc $rc) — 다음 갈래 기동 안 함"; exit 4; }
done
[ "$DRY" = 1 ] && { log "DRYRUN 끝"; exit 0; }
"$PY" $R/tools/b2d_improve/judge_t24_20261203.py > $C/judge_last.out 2>&1
log "판정: $(grep -E '"final_bundle"|"adopt"' $C/judge_last.out | tr -d '\n ' | cut -c1-300)"
