#!/bin/bash
# 수정(2026-11-30): 새 파일 — B2D 대조 실험(docs/b2d_hipad_control_20261130.md) GPU 대기기. 사용자 승인 11-30 "권장안대로 진행".
#   실행은 사본으로(실행 중 스크립트 편집 금지): cp 이 파일 → *.run_<시각>.sh 로 setsid nohup 기동. 실행기도 시작 때 사본을 만들어 그 사본을 쓴다.
#
# [GPU 를 잡는 조건 — 모두, IDLE_MIN_S(기본 15 분) 동안 계속 성립해야 함]
#   (1) 그 GPU 의 연산 프로세스 0 개(nvidia-smi compute-apps), 여유 메모리 ≥ 100 GB,
#   (2) 그 GPU 를 쓰는 nuScenes 체인이 끝남: GPU0·3 ← 언어+DN 체인(dn_final_chain_20261127.run_1127_2035.sh),
#       GPU1·2 ← base_dn 체인(.run_1130_0821_base_dn.sh) — 11-30 사용자 결정으로 STOP(GPU1·2 반납). 언어 체인은 GPUS_OK="3 0" 고정이라 1·2 를 안 쓴다.
#       splat val 기록(.run_1130_0912.sh)은 GPU1·2 에 짧은 기록 작업만 올리고 CarlaUE4 가 떠 있으면 띄우지 않으므로 GPU 조건에서 빼고
#       아래 [양보] 의 로그 감시로 처리한다(이 체인은 base_dn 시드를 기다려 끝나지 않을 수 있어, 종료를 조건으로 두면 영원히 못 잡음).
#   (3) nuScenes claims 폴더 3 곳(언어 체인·base_dn·지도 정제기)에 그 GPU 의 살아 있는 claim 없음,
#   (4) 다른 CarlaUE4 없음.
#   15 분 연속 조건: 지도 정제기 대기기(PID 298659)는 5 분마다 빈 GPU 를 찾으므로, 15 분 동안 아무도 안 가져간 GPU 만 쓴다(nuScenes 우선).
# [잡기] 지도 정제기 체인의 GPU 잠금(results/nusc_dn_mapdiff_20261130/.gpu.lock, flock) 안에서 재확인 후, 그 체인의 claims 폴더에
#   gpu<g>.<HOLDER_PID> 를 쓴다(그 체인 gpu_ok 의 gpu_claimed 가 살아 있는 pid 의 claim 을 존중함). HOLDER = 이 용도만의 'sleep' 프로세스
#   (자기 세션) — 그 체인이 STOP 등으로 kill_all_ours(claims pid 의 프로세스 그룹 TERM)를 해도 CARLA 가 아니라 이 sleep 만 끝난다.
#   다른 두 nuScenes 체인은 claims 를 메모리 예약(10 분)으로만 쓰고 자기 GPU(0·3 / 1·2)만 쓰므로, (2) 로 그 체인이 끝난 GPU 만 쓴다.
#   모든 nuScenes 체인은 CarlaUE4 가 떠 있으면 새 GPU 작업을 띄우지 않는다(각 스크립트 pgrep 검사) → CARLA 실행 중에는 nuScenes 새 단계가 멈춘다.
# [양보] CARLA 를 존중하는 nuScenes 체인(지도 정제기·base_dn·splat 기록 — 모두 CarlaUE4 가 떠 있으면 새 GPU 작업을 안 띄움)이 살아 있을 때:
#   (a) 그 체인의 run.log 에 CARLA 실행 뒤 'GPU 대기' 줄이 새로 생기거나(splat: 'CARLA 실행 중', 지도 정제기: '빈 GPU 없음', base_dn: '여유 GPU'),
#   (b) 내 GPU 가 아닌 GPU h 가 (잡을 때는 바빴는데) 연산 프로세스 0·여유 ≥ 100 GB 로 YIELD_IDLE_S(10 분) 넘게 비어 있으면
#   nuScenes 체인이 CARLA 때문에 못 잡고 있다고 보고 YIELD 표식. 언어 체인은 CARLA 를 보지 않고 GPU0·3 만 쓰므로 양보 대상이 아니다. → 실행기가 자기 평가기·CARLA 를 끝냄(rc 6) → claim 반납 → 다시 대기.
#   진행 중이던 경로는 재개 때 처음부터 다시 돈다(건너뛰지 않음).
# [보호] STOP 파일($C/STOP) → 실행기 정리 후 끝. 실행기 rc 4(VK_ERROR_DEVICE_LOST)·5(내 GPU 에 남의 연산 프로세스) → 끝(사람 확인 필요).
# [단계] timing(경로 1개, 시간 실측) → V1 r1 → V1 r2 → V2 r1 → V2 r2. 각 단계 = evaluation/ 아래 새 이름, DONE 표식이 있으면 넘어감.
set -u
R=/home1/irteam/data-vol1/src/HiP-AD_refactor
cd "$R" || exit 1
C=$R/results/b2d_hipad_control_20261130
STOP=$C/STOP YIELD=$C/YIELD LOG=$C/waiter.log
mkdir -p "$C"
exec 6>"$C/.waiter.lock"; flock -n 6 || { echo "이미 실행 중($C/.waiter.lock)"; exit 1; }
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
die() { log "[중단] $*"; release_claim; exit 1; }

MAPDIFF_R=$R/results/nusc_dn_mapdiff_20261130
CLAIM_DIRS="$R/results/nusc_dn_final_20261127/claims $R/results/nusc_dn_final_base_dn_20261130/claims $MAPDIFF_R/claims"
LANG_PAT="dn_final_chain_20261127.run_1127_2035.sh"
BASE_PAT="dn_final_chain_20261127.run_1130_0821_base_dn.sh"
SPLAT_PAT="splat_lang_gain_val_record_20261130.run_1130_0912.sh"
IDLE_MIN_S=${IDLE_MIN_S:-900}
YIELD_IDLE_S=${YIELD_IDLE_S:-600}
POLL_S=${POLL_S:-60}
FREE_MIN_MIB=100000
TS=$(date +%m%d_%H%M)
RUNNER_SRC=$R/bench2drive/leaderboard/scripts/run_eval_b2d_hipad_control_20261130.sh
RUNNER=$R/bench2drive/leaderboard/scripts/run_eval_b2d_hipad_control_20261130.run_$TS.sh
cp "$RUNNER_SRC" "$RUNNER" || exit 1
V1=$R/configs/b2d/hipad_control/official_rescore_off0384.py
V2=$R/configs/b2d/hipad_control/official_rescore_off0.py
X60=$C/control60.xml X1=$C/timing1.xml
#        이름                                   config xml   조각 동시
STEPS=("b2d_hipad_official_ctrl_timing1        $V1   $X1   1    1"
       "b2d_hipad_official_ctrl_v1_off0384_r1  $V1   $X60  12   4"
       "b2d_hipad_official_ctrl_v1_off0384_r2  $V1   $X60  12   4"
       "b2d_hipad_official_ctrl_v2_off0_r1     $V2   $X60  12   4"
       "b2d_hipad_official_ctrl_v2_off0_r2     $V2   $X60  12   4")

# ---------------------------------------------------------------- GPU 판단
chain_alive() { pgrep -f "$1" > /dev/null; }
owner_done() { case $1 in 0|3) ! chain_alive "$LANG_PAT" ;; 1|2) ! chain_alive "$BASE_PAT" ;; *) return 1 ;; esac; }   # 11-30 갱신: splat 은 양보 감시로
MAPDIFF_PAT="dn_mapdiff_chain_20261130.run_"
# CARLA 를 존중하는 체인: "프로세스 패턴|run.log|대기 줄 패턴"
CARLA_RESPECT=("$SPLAT_PAT|$R/results/splat_lang_gain_20261130/run.log|CARLA 실행 중"
               "$MAPDIFF_PAT|$MAPDIFF_R/run.log|빈 GPU 없음"
               "$BASE_PAT|$R/results/nusc_dn_final_base_dn_20261130/run.log|여유 GPU")
respect_alive() { local e; for e in "${CARLA_RESPECT[@]}"; do chain_alive "${e%%|*}" && return 0; done; return 1; }
napps() { local u; u=$(nvidia-smi -i "$1" --query-gpu=uuid --format=csv,noheader | head -1); nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null | grep -c "$u"; }
freemib() { nvidia-smi -i "$1" --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }
gpu_empty() { [ "$(napps "$1")" = 0 ] && [ "$(freemib "$1")" -ge $FREE_MIN_MIB ]; }
claimed_by_others() {
    local d f p; for d in $CLAIM_DIRS; do for f in "$d"/gpu"$1".*; do [ -f "$f" ] || continue; p=${f##*.}
        [ -n "${HOLDER:-}" ] && [ "$p" = "$HOLDER" ] && continue
        kill -0 "$p" 2>/dev/null && return 0; done; done
    return 1
}
carla_running() { pgrep -f CarlaUE4 > /dev/null; }
eligible() { owner_done "$1" && gpu_empty "$1" && ! claimed_by_others "$1" && ! carla_running; }

GPU= HOLDER=
release_claim() {
    [ -n "${HOLDER:-}" ] || return 0
    HOLDER=$(cut -d' ' -f1 "$C/claim_gpu$GPU" 2>/dev/null || echo "$HOLDER")   # 감시(하위 셸)가 holder 를 새로 만들었을 수 있음
    rm -f "$MAPDIFF_R/claims/gpu$GPU.$HOLDER" "$C/claim_gpu$GPU"
    kill -TERM "$HOLDER" 2>/dev/null; log "GPU$GPU claim 반납(holder $HOLDER)"; HOLDER=
}
trap 'release_claim' EXIT
trap 'log "INT/TERM — 실행기 정리"; [ -n "${RPID:-}" ] && kill -TERM "$RPID" 2>/dev/null; wait "${RPID:-0}" 2>/dev/null; release_claim; exit 130' INT TERM
make_holder() {
    setsid sleep infinity < /dev/null > /dev/null 2>&1 6>&- &
    HOLDER=$!
    echo "$(date +%s) b2d_hipad_control_waiter(CARLA, $C)" > "$MAPDIFF_R/claims/gpu$GPU.$HOLDER"
    echo "$HOLDER $(date '+%F %T')" > "$C/claim_gpu$GPU"
}
acquire() {   # acquire <g>: 지도 정제기 GPU 잠금 안에서 재확인 + claim
    local g=$1 ok=1
    exec 8>"$MAPDIFF_R/.gpu.lock"
    flock -w 120 8 || { exec 8>&-; return 1; }
    eligible "$g" || ok=0
    if [ $ok = 1 ]; then GPU=$g; make_holder; fi
    flock -u 8; exec 8>&-
    [ $ok = 1 ]
}

wait_for_gpu() {
    declare -A since=()
    local g now n=0
    while :; do
        [ -f "$STOP" ] && { log "STOP — 대기 중 종료"; exit 0; }
        now=$(date +%s)
        for g in 0 1 2 3; do
            if eligible "$g"; then
                [ -z "${since[$g]:-}" ] && since[$g]=$now
                if [ $((now - since[$g])) -ge "$IDLE_MIN_S" ]; then
                    if acquire "$g"; then log "GPU$g 잡음(빈 상태 $((now - since[$g])) s, holder $HOLDER, claim $MAPDIFF_R/claims/gpu$g.$HOLDER)"; return 0; fi
                    since[$g]=
                fi
            else since[$g]=; fi
        done
        [ $((n % 30)) = 0 ] && log "대기: 조건 맞는 GPU 없음(연산 0·여유≥100GB·해당 nuScenes 체인 종료·claim 없음·CARLA 없음 — ${IDLE_MIN_S}s 연속). 상태: $(for g in 0 1 2 3; do echo -n "g$g[apps $(napps $g) owner_done $(owner_done $g && echo y || echo n)] "; done)"
        n=$((n + 1)); sleep "$POLL_S"
    done
}

# ---------------------------------------------------------------- 실행 중 감시(양보 판단·holder 유지)
monitor() {   # monitor <runner pid> — 백그라운드
    local rp=$1 h now
    declare -A busy0=() idle=() lsz=()
    local e pat lf wp
    for h in 0 1 2 3; do [ "$h" = "$GPU" ] && continue; gpu_empty "$h" || busy0[$h]=1; done
    for e in "${CARLA_RESPECT[@]}"; do lf=$(echo "$e" | cut -d'|' -f2); lsz[$lf]=$(stat -c %s "$lf" 2>/dev/null || echo 0); done
    while kill -0 "$rp" 2>/dev/null; do
        sleep "$POLL_S"; now=$(date +%s)
        for e in "${CARLA_RESPECT[@]}"; do   # (a) 대기 줄 감시
            pat=${e%%|*}; lf=$(echo "$e" | cut -d'|' -f2); wp=${e##*|}
            chain_alive "$pat" || continue
            if [ -f "$lf" ] && tail -c +$(( ${lsz[$lf]:-0} + 1 )) "$lf" 2>/dev/null | grep -q "$wp" && [ ! -f "$YIELD" ]; then
                echo "$(date '+%F %T') $(basename "$(dirname "$lf")") 가 CARLA 실행 중 GPU 대기 줄을 남김('$wp')" > "$YIELD"
                echo "[$(date '+%F %T')] 양보 표식: $(cat "$YIELD")" >> "$LOG"
            fi
        done
        HOLDER=$(cut -d' ' -f1 "$C/claim_gpu$GPU" 2>/dev/null)
        if ! kill -0 "$HOLDER" 2>/dev/null; then   # 지도 정제기가 kill_all_ours 등으로 holder 를 끝냈으면 claim 다시(새 pid 는 claim_gpu 파일로 주 셸에 전달)
            echo "[$(date '+%F %T')] holder $HOLDER 사라짐 — claim 다시" >> "$LOG"
            rm -f "$MAPDIFF_R/claims/gpu$GPU.$HOLDER"; make_holder
        fi
        respect_alive || { idle=(); continue; }   # (b) 는 CARLA 를 존중하는 체인이 살아 있을 때만
        for h in 0 1 2 3; do
            [ "$h" = "$GPU" ] && continue
            if gpu_empty "$h"; then
                if [ -n "${busy0[$h]:-}" ]; then
                    [ -z "${idle[$h]:-}" ] && idle[$h]=$now
                    if [ $((now - idle[$h])) -ge "$YIELD_IDLE_S" ] && [ ! -f "$YIELD" ]; then
                        echo "$(date '+%F %T') GPU$h 가 CARLA 실행 중 $((now - idle[$h])) s 비어 있음(nuScenes 체인이 CARLA 때문에 못 잡는 것으로 봄)" > "$YIELD"
                        echo "[$(date '+%F %T')] 양보 표식: $(cat "$YIELD")" >> "$LOG"
                    fi
                fi
            else busy0[$h]=1; idle[$h]=; fi
        done
    done
}

step_done() { [ -f "$R/evaluation/$1/custom_$(basename "$2" .xml)/DONE" ]; }
eta_note() {   # timing 단계 뒤: 경로 1 개의 벽시계/게임 시간
    CUDA_VISIBLE_DEVICES="" python3 - "$R/evaluation/b2d_hipad_official_ctrl_timing1/custom_timing1/ckpt/n1/custom_timing1_s0of1.json" <<'EOF' | tee -a "$LOG" > "$C/eta.txt"
import json, sys
r = json.load(open(sys.argv[1]))["_checkpoint"]["records"][0]
s, g = r["meta"]["duration_system"], r["meta"]["duration_game"]
print(f"[timing] route {r['route_id']} {r['status']} 벽시계 {s:.0f} s / 게임 {g:.0f} s (배율 {s / max(g, 1e-6):.1f}).")
print(f"  추정(동시 4, 경로당 게임 최대 200 s 가정 상한): 60 경로 1 회 ≈ {60 * 200 * s / max(g, 1e-6) / 4 / 3600:.1f} h 이하, 4 회 ≈ {4 * 60 * 200 * s / max(g, 1e-6) / 4 / 3600:.1f} h 이하(동시 4 개의 렌더링 경합은 미반영)")
EOF
}

# ---------------------------------------------------------------- 시작
source /home1/irteam/data-vol1/hipad_env.sh > /dev/null 2>&1 || exit 1
cd "$R"
rm -f "$YIELD"
log "=== B2D 대조 실험 대기기 시작(pid $$, 실행기 사본 $RUNNER) — STOP: $STOP ==="
while :; do
    all=1
    for st in "${STEPS[@]}"; do
        read -r NAME CFG XML NS PAR <<< "$st"
        step_done "$NAME" "$XML" && continue
        all=0
        [ -n "$HOLDER" ] || wait_for_gpu
        [ -f "$STOP" ] && { log "STOP"; exit 0; }
        log "단계 $NAME 시작: GPU$GPU, config $(basename "$CFG"), 경로 $(basename "$XML"), 조각 $NS 동시 $PAR"
        GPU=$GPU B2D_ALLOW_GPU=$GPU RUN_NAME=$NAME CFG=$CFG ROUTE_SET=$XML NUM_SPLITS=$NS PARALLEL=$PAR CTRL_DIR=$C \
            setsid bash "$RUNNER" >> "$C/runner_$NAME.log" 2>&1 < /dev/null 6>&- &
        RPID=$!
        monitor "$RPID" &
        MPID=$!
        wait "$RPID"; rc=$?; RPID=
        kill "$MPID" 2>/dev/null; wait "$MPID" 2>/dev/null
        log "단계 $NAME 실행기 rc=$rc (로그 $C/runner_$NAME.log)"
        case $rc in
            0) step_done "$NAME" "$XML" || die "rc 0 인데 DONE 없음 — $C/runner_$NAME.log 확인"
               [ "$NAME" = b2d_hipad_official_ctrl_timing1 ] && eta_note ;;
            6) if [ -f "$STOP" ]; then log "STOP — 정리 후 종료"; exit 0; fi
               log "양보(YIELD) — claim 반납 후 다시 대기(이 단계는 재개 시 이어서, 진행 중 경로는 처음부터)"; rm -f "$YIELD"; release_claim; break ;;
            4) die "VK_ERROR_DEVICE_LOST — evaluation/$NAME/*/DEVICE_LOST, 원인 확인 전 재시작 안 함" ;;
            5) die "내 GPU 에 남의 연산 프로세스 — evaluation/$NAME/*/FOREIGN_GPU_PROC, 확인 필요" ;;
            *) die "실행기 실패 rc $rc — $C/runner_$NAME.log 확인(건너뛰지 않음)" ;;
        esac
    done
    [ $all = 1 ] && break
done
log "=== 모든 단계 완료 ==="
