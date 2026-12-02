#!/bin/bash
# 수정(2026-11-17): 사용자 요청 "B2D MCMC SFT train 덤프를 여러 GPU 로 병렬(내용 불변)" — 새 파일. 기동은 검토 2회 통과 뒤.
#   사용자 결정(11-17 05:10): 이번 덤프에 한해 GPU0(장시간)·GPU1·GPU3 를 GPU2 와 함께 쓴다, 예열 W=500.
#   실행 중인 체인 scripts/b2d/mcmc_sft_b2d_20261112.sh 는 고치지 않는다. 그 체인은
#     (a) 학생 체인 완료("=== 완료:" + 잠금 풀림) 뒤 (b) GPU2 계산 프로세스 0 개를 기다렸다가(최상위 wait_until gpu_idle)
#     (c) dump_stage: claim_dir $DUMP_DIR(표식 .chain_b2d_mcmc_sft 있으면 통과) → .dump_done 있으면 덤프 건너뜀.
#   그래서 이 런처는
#     1) $DUMP_DIR 에 진행 표식 .parallel_pending 만 두고(체인 표식 .chain_b2d_mcmc_sft 는 검사 통과 직전까지 쓰지 않는다 → 런처가
#        도중에 죽어도 체인 claim_dir 은 이 폴더를 거부하고 멈춘다) GPU0·1·3(EMA 준비 즉시, 각 GPU 가 비면)과 GPU2(학생 체인 완료 뒤)
#        에서 --parallel 워커로 샤드를 채운다. 샤드 = folder 연속 구간 100 개(--runs_per_shard 100 → train 48 샤드; 순차 체인의 200 과
#        manifest 가 달라 체인의 순차 덤프는 이 폴더에서 시작조차 못 한다 — 같은 폴더 동시 기록이 원천적으로 없다).
#     2) GPU2 붙잡기(gpu_hold_b2d.py, 작은 CUDA 문맥): 학생 체인의 마지막 평가(${S2}_ema_openloop, test.py 가 GPU2 에 올라와
#        있음)가 도는 동안 시작한다 → 그 평가가 끝난 뒤에도 GPU2 는 한 순간도 비지 않는다(학생 체인 완료 ↔ 체인 GPU 대기 사이 경쟁 없음).
#        붙잡기는 $DUMP_DIR/.dump_done 이 생겨야만 스스로 놓는다(검사 실패·중단이면 계속 쥔다 → 사람이 결정).
#     3) 모든 샤드 → tools/mcmc_sft/verify_parallel_dump_b2d.py 통과 → 체인 표식 기록 → .dump_done (붙잡기 해제 → 체인 진행, 덤프 건너뜀).
#        실패: 폴더를 옮기지 않는다. 바로 .parallel_stopped 를 쓰고(체인 표식 없음 → 체인 claim_dir 이 거부), GPU2 를 쥔 채 정지.
#     4) 워커가 0 이 아닌 값으로 끝나면: 시그널 종료(rc>=128)·체인과 같은 일시 오류 문구면 그 GPU 에서 최대 MAX_RESTART 회 다시
#        띄운다(죽은 claim 인수는 샤드당 --max_takeovers 2 회). 그 밖(결정적 오류)은 전체 중단: 이 런처가 띄운 워커 프로세스 그룹만
#        PGID 로 정리하고 붙잡기는 남긴 채 정지. 단 빌린 GPU(0·1·3) 슬롯의 "CUDA out of memory" 는 그 슬롯만 퇴역(재기동 없음,
#        그 워커의 죽은 claim 은 claims.lock 안에서 지워 다른 워커가 인수 횟수 소모 없이 가져감); GPU2 슬롯 OOM 은 전체 정지.
#        정지 때 .parallel_stopped·로그에 복구 절차(순차 전환 / 병렬 재개)를 적는다(docs/b2d_dump_parallel_20261117.md 와 같음). TERM·INT·HUP 을 받아도 같은 정지. 학생 체인이 죽으면([중단] 줄, 또는 완료 줄 없이
#        잠금이 풀림) 기다리지 않고 정지. 앞선 런처의 고아 워커·claim·붙잡기가 살아 있으면 시작을 거부한다.
#   전제: tools/mcmc_sft/dump_plan_modes_b2d.py 에 docs/b2d_dump_parallel_20261117.diff 가 검토 2회 뒤 적용돼 있어야 한다.
#   사용: setsid nohup bash scripts/b2d/dump_parallel_b2d_20261117.sh > results/cloud_b2d_dump_parallel.log 2>&1 < /dev/null &
#   스모크(LAUNCH_SMOKE=1): DUMP_DIR 은 results/mcmc_sft_b2d/smoke_* 아래만, 아래 변수들을 환경으로 덮어쓸 수 있다(실제 실행에선 무시).
source /home1/irteam/data-vol1/hipad_env.sh || { echo "hipad_env.sh source 실패"; exit 1; }
cd /home1/irteam/data-vol1/src/HiP-AD_refactor || exit 1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2   # 워커당 연산 스레드 상한(CPU 할당 60 코어)
source scripts/common.sh
set -e
unset HIPAD_DAF_DETERMINISTIC
SMOKE=${LAUNCH_SMOKE:-0}
S2=hipad_b2d_laq_v2_teacher_stage2_e3_nuim
M2=176064
TEST_CFG=configs/b2d/v2_teacher/stage2/test_e3_nuim.py
DUMP_PY=tools/mcmc_sft/dump_plan_modes_b2d.py
OWN_MARK=.chain_b2d_mcmc_sft
WARMUP=500
RUNS_PER_SHARD=100                  # train 4,750 folder 구간 → 48 샤드(중앙 5,237 프레임), 예열 추가 47 × 500 = 23,500 프레임(+10.0 %)
PAR_GPUS="0 1 3"
HOLD_GPU=2
PROCS_PER_GPU=${PROCS_PER_GPU:-2}   # 한 프로세스는 GPU 를 ~36% 만 쓴다(스모크 실측) → GPU 당 2 프로세스
DUMP_WORKERS=${DUMP_WORKERS:-3}     # 4 GPU × 2 × 3 = 로더 24 개(CPU 할당 60 코어)
MAX_RESTART=${MAX_RESTART:-2}       # GPU 당 일시 오류 재기동 한도
POLL=${POLL:-20}
S2_CHAIN_LOG=results/cloud_gpu2_b2d_v2_teacher_e3_nuim.log
S2_LOCK=results/.${S2}_chain.lock
BASE_CK=results/$S2/iter_${M2}_ema.pth
DUMP_DIR=results/mcmc_sft_b2d/dump_train_s2e3nuim_ema
LAST_EVAL_PAT="tools/test.py .*--out evaluation/${S2}_ema_openloop/results.pkl"
PENDING=.parallel_pending
EXTRA_DUMP_ARGS=""
SKIP_EMA_WAIT=0
IDLE_CHECK=1
if [ "$SMOKE" = 1 ]; then
    DUMP_DIR=${DUMP_DIR_SMOKE:?}; BASE_CK=${BASE_CK_SMOKE:?}; S2_CHAIN_LOG=${S2_CHAIN_LOG_SMOKE:?}; S2_LOCK=${S2_LOCK_SMOKE:?}
    LAST_EVAL_PAT=${LAST_EVAL_PAT_SMOKE:?}; PAR_GPUS=${PAR_GPUS_SMOKE:?}; HOLD_GPU=${HOLD_GPU_SMOKE:?}
    DUMP_PY=${DUMP_PY_SMOKE:-$DUMP_PY}; EXTRA_DUMP_ARGS=${EXTRA_DUMP_ARGS_SMOKE:-}; RUNS_PER_SHARD=${RUNS_PER_SHARD_SMOKE:-$RUNS_PER_SHARD}; WARMUP=${WARMUP_SMOKE:-$WARMUP}; SKIP_EMA_WAIT=1; IDLE_CHECK=${IDLE_CHECK_SMOKE:-1}
    case "$DUMP_DIR" in results/mcmc_sft_b2d/smoke_*) ;; *) die "스모크 DUMP_DIR 은 results/mcmc_sft_b2d/smoke_* 아래만" ;; esac
fi
OOM_RE="CUDA out of memory|OutOfMemoryError"
TRANSIENT_RE="Input/output error|Errno 5\b|Stale file handle|Errno 116|DataLoader worker \(pid [0-9]+\) is killed"

exec 7>"results/.b2d_dump_parallel${SMOKE/1/_smoke}.lock"; flock -n 7 || die "이 런처가 이미 실행 중"
grep -q -- "--max_takeovers" "$DUMP_PY" || die "$DUMP_PY 에 --parallel 수정이 없다(docs/b2d_dump_parallel_20261117.diff 적용·검토 2회 먼저)"

gpu_apps() { nvidia-smi -i "$1" --query-compute-apps=pid --format=csv,noheader | tr -d ' ' | grep -v '^$' || true; }
gpu_idle() { [ "$IDLE_CHECK" = 0 ] && return 0; [ -z "$(gpu_apps "$1")" ]; }
last_stage_line() { grep -E "^\[[^]]+\] (===|\[중단\])" "$S2_CHAIN_LOG" 2>/dev/null | tail -1 || true; }
student_done() {
    [[ "$(last_stage_line)" == *"=== 완료:"* ]] || return 1
    if [ -e "$S2_LOCK" ] && ! ( exec 9<"$S2_LOCK"; flock -n 9 ); then return 1; fi
    return 0
}
student_dead() {  # [중단] 줄, 또는 완료 줄 없이 잠금이 풀림(시그널·OOM 종료)
    local last; last=$(last_stage_line)
    [[ "$last" == *"[중단]"* ]] && return 0
    [[ "$last" == *"=== 완료:"* ]] && return 1
    [ -e "$S2_LOCK" ] && ( exec 9<"$S2_LOCK"; flock -n 9 ) && return 0
    return 1
}
last_eval_on_gpu() {  # 학생 체인의 마지막 평가 test.py 가 HOLD_GPU 계산 프로세스로 올라와 있음
    local p apps; apps=$(gpu_apps "$HOLD_GPU")
    for p in $(pgrep -f "$LAST_EVAL_PAT" || true); do grep -qx "$p" <<<"$apps" && return 0; done
    return 1
}
ema_ready() {
    student_dead && stop_hard "학생 체인이 죽었다(마지막 단계 줄: $(last_stage_line))"
    [ -f "results/$S2/iter_$M2.pth" ] && [ -f "results/$S2/ema_iter_$M2.pth" ] && [ -f "$BASE_CK" ] || return 1
    grep -qE "TRAIN DONE results/${S2}\$" "$S2_CHAIN_LOG" 2>/dev/null || return 1
    grep -qF "[ema_to_ckpt] $BASE_CK:" "$S2_CHAIN_LOG" 2>/dev/null || return 1
    local a b; a=$(stat -c %s "$BASE_CK"); sleep 60; b=$(stat -c %s "$BASE_CK"); [ "$a" = "$b" ] || return 1
    CUDA_VISIBLE_DEVICES="" $PY - "$BASE_CK" "$M2" <<'PYEOF'
import sys, torch
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)   # 저장소 자체 체크포인트
sd = ck.get("state_dict", ck)
assert len(sd) > 100, len(sd)
ema = ck["meta"]["ema"]
assert ema["n_updates"] > 0 and ema["source"].endswith(f"ema_iter_{sys.argv[2]}.pth"), ema
PYEOF
}
safe_missing() {  # n_missing 실패(일시 NFS 오류 등)가 set -e 로 런처를 조용히 죽이지 않게: 5 회 재시도 후 실패 반환
    local i v
    for i in 1 2 3 4 5; do
        if v=$(n_missing 2>>"$DUMP_DIR/launcher_errors.log") && [[ "$v" =~ ^[0-9]+$ ]]; then echo "$v"; return 0; fi
        sleep 10
    done
    return 1
}
release_dead_claims() {  # $1 = 끝난 워커 pid. claims.lock(flock) 안에서 그 pid 가 쓴 claim 중 소유자가 죽은 것만 지운다
    local f p c
    (
        flock 8
        for f in "$DUMP_DIR"/shard_*.claim; do
            [ -f "$f" ] || continue; read -r _ p c _ < "$f" || continue
            if [ "$p" = "$1" ] && [ "$(proc_start "$p")" != "$c" ]; then rm -f "$f"; echo "$f"; fi
        done
    ) 8>>"$DUMP_DIR/claims.lock"
}
n_missing() {
    $PY - "$DUMP_DIR" <<'PYEOF'
import json, os, sys
d = sys.argv[1]; p = os.path.join(d, "manifest.json")
if not os.path.exists(p):
    print(10 ** 6); sys.exit()
n = len(json.load(open(p))["shards"])
print(sum(not os.path.exists(os.path.join(d, f"shard_{k:04d}.npz")) for k in range(n)))
PYEOF
}
proc_start() { local t; t=$(cat /proc/$1/stat 2>/dev/null) || return 0; t=${t##*) }; set -- $t; echo "${20}"; }
orphans() {  # 이 폴더를 쓰는 살아 있는 덤프 프로세스·claim 소유자·붙잡기(앞선 런처가 남긴 것)
    local p f c
    pgrep -f "dump_plan_modes_b2d.py .*--out $DUMP_DIR( |$)" || true
    for f in "$DUMP_DIR"/*.claim; do
        [ -f "$f" ] || continue; read -r _ p c _ < "$f" || continue
        [ -n "$p" ] && [ "$(proc_start "$p")" = "$c" ] && echo "$p"
    done
    if [ -f "$DUMP_DIR/.gpu_hold_pid" ]; then p=$(cat "$DUMP_DIR/.gpu_hold_pid"); kill -0 "$p" 2>/dev/null && echo "$p"; fi
    return 0
}
chain_dump_running() { pgrep -f "dump_plan_modes_b2d.py .*--out $DUMP_DIR( |$)" | while read -r p; do tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | grep -q -- "--parallel" || echo "$p"; done; }

# ---- 워커·붙잡기 관리(PID = setsid 그룹 리더 = PGID; 이 런처가 띄운 것만 다룬다)
declare -A WGPU WKEY WLOG RESTARTS STARTED RETIRED   # 키 = 역할+GPU (p<g> = GPU0·1·3 슬롯, h<g> = GPU2 슬롯)
WPIDS=()
HOLD_PID=""

worker_start() {  # $1 GPU, $2 슬롯 키
    local g=$1 lg
    lg="$DUMP_DIR/par_gpu${g}_$(date +%m%d_%H%M%S)_$RANDOM.log"
    setsid env CUDA_VISIBLE_DEVICES=$g HIPAD_ALLOW_GPU0=1 HIPAD_B2D_DUMP_ALLOW_GPU13=1 PYTHONPATH=. \
        $PY $DUMP_PY "$TEST_CFG" "$BASE_CK" --split train --out "$DUMP_DIR" --workers "$DUMP_WORKERS" --runs_per_shard "$RUNS_PER_SHARD" \
        --parallel --warmup_frames "$WARMUP" --max_takeovers 2 $EXTRA_DUMP_ARGS > "$lg" 2>&1 < /dev/null 7>&- &
    WPIDS+=($!); WGPU[$!]=$g; WKEY[$!]=$2; WLOG[$!]=$lg
    log "워커 기동 GPU$g pid/pgid $! → $lg"
}
live_workers() { local p n=0; for p in "${WPIDS[@]}"; do kill -0 "$p" 2>/dev/null && n=$((n + 1)); done; echo $n; }
kill_workers() {
    local p
    for p in "${WPIDS[@]}"; do kill -TERM -- -"$p" 2>/dev/null || true; done
    sleep 15
    for p in "${WPIDS[@]}"; do kill -KILL -- -"$p" 2>/dev/null || true; done
}
hold_start() {
    [ -n "$HOLD_PID" ] && return 0
    local lg="$DUMP_DIR/gpu_hold_$(date +%m%d_%H%M%S).log" i
    setsid env CUDA_VISIBLE_DEVICES=$HOLD_GPU $PY tools/mcmc_sft/gpu_hold_b2d.py --release "$DUMP_DIR/.dump_done" > "$lg" 2>&1 < /dev/null 7>&- &
    HOLD_PID=$!
    for i in $(seq 1 60); do grep -qx "$HOLD_PID" <<<"$(gpu_apps "$HOLD_GPU")" && break; sleep 2; done
    grep -qx "$HOLD_PID" <<<"$(gpu_apps "$HOLD_GPU")" || stop_hard "GPU$HOLD_GPU 붙잡기(pid $HOLD_PID)가 120 초 안에 nvidia-smi 에 안 보인다"
    echo "$HOLD_PID" > "$DUMP_DIR/.gpu_hold_pid"
    log "GPU$HOLD_GPU 붙잡기 시작 pid $HOLD_PID (풀림 = $DUMP_DIR/.dump_done) → $lg"
}
recovery_text() {
    local hp=${HOLD_PID:-$(cat "$DUMP_DIR/.gpu_hold_pid" 2>/dev/null || echo 없음)}
    cat <<EOT
[복구 절차] (docs/b2d_dump_parallel_20261117.md)
 공통: 살아 있는 병렬 워커가 있으면 PGID 로 정리(kill -TERM -- -<PGID>, 목록: pgrep -f "dump_plan_modes_b2d.py .*--out $DUMP_DIR"). pkill 금지.
 A) 순차 덤프로 되돌리기: (1) mv $DUMP_DIR ${DUMP_DIR}.parallel_failed_\$(date +%m%d_%H%M)  (2) kill -TERM $hp  (GPU$HOLD_GPU 붙잡기 해제)
    → 체인이 GPU$HOLD_GPU 대기 중이면 새 폴더로 원래 순차 덤프를 한다. 체인이 claim_dir 에서 이미 죽었으면 (1)(2) 뒤 체인을 다시 띄운다.
 B) 병렬 재개: (1) 원인 확인 (2) rm $DUMP_DIR/.parallel_stopped  (3) kill -TERM $hp  (4) 같은 명령으로 런처 재기동(이미 만든 샤드는 건너뜀,
    붙잡기는 새로 잡음)  (5) 체인이 claim_dir 에서 죽었으면 $DUMP_DIR/.dump_done 이 생긴 뒤에만 체인을 다시 띄운다.
    주의: (3)~(4) 사이 GPU$HOLD_GPU 가 비면 체인이 claim_dir 에 들어가 표식 없음으로 멈춘다(정상 — (5) 로 처리).
EOT
}
stop_hard() {  # 정지: 정지 기록을 먼저 쓰고 워커 정리, 붙잡기는 남김. 체인 표식은 이 시점까지 없다(검사 통과 직전에만 씀)
    trap - TERM INT HUP
    log "[정지 사유] $*"
    [ -d "$DUMP_DIR" ] && { echo "$(date) $*"; recovery_text; } >> "$DUMP_DIR/.parallel_stopped"
    [ -f "$DUMP_DIR/$OWN_MARK" ] && [ ! -f "$DUMP_DIR/.dump_done" ] && mv "$DUMP_DIR/$OWN_MARK" "$DUMP_DIR/$OWN_MARK.stopped"
    kill_workers
    recovery_text
    die "병렬 덤프 정지 — $DUMP_DIR 그대로 둠(이동 안 함), 체인 표식 없음(체인 claim_dir 이 거부하고 멈춤), GPU$HOLD_GPU 붙잡기 pid ${HOLD_PID:-없음} 유지. 사람 확인 필요"
}
trap 'stop_hard "시그널 받음(TERM/INT/HUP)"' TERM INT HUP

log "=== B2D 병렬 덤프 런처 (SMOKE=$SMOKE, GPU $PAR_GPUS + $HOLD_GPU, 예열 $WARMUP, GPU 당 $PROCS_PER_GPU 프로세스 × 로더 $DUMP_WORKERS) ==="
if [ "$SKIP_EMA_WAIT" = 0 ]; then
    until ema_ready; do log "2단계 EMA 준비 대기(60초 뒤 재확인)"; sleep 60; done
    log "[대기 통과] $BASE_CK"
    CUDA_VISIBLE_DEVICES="" PYTHONPATH=. $PY tools/navsim/grpo/check_load.py --config "$TEST_CFG" --ckpt "$BASE_CK" || die "엄격 적재 실패"
fi
[ -f "$DUMP_DIR/.dump_done" ] && { log "이미 .dump_done — 끝"; exit 0; }
if [ -e "$DUMP_DIR" ] && [ ! -f "$DUMP_DIR/$PENDING" ]; then die "$DUMP_DIR 가 있고 이 런처의 진행 표식($PENDING)이 없다 — 덮어쓰지 않음"; fi
[ -f "$DUMP_DIR/.parallel_stopped" ] && die "$DUMP_DIR/.parallel_stopped 가 있다(앞선 정지) — 사람이 확인하고 지운 뒤 다시"
o=$(orphans | sort -u | tr '\n' ' '); [ -z "${o// }" ] || die "앞선 런처의 프로세스가 살아 있다(PID $o) — 시작 거부(사람 확인)"
[ -z "$(chain_dump_running)" ] || die "체인의 순차 덤프가 이미 $DUMP_DIR 에서 돌고 있다(PID $(chain_dump_running)) — 병렬 시작 안 함"
if student_done; then
    log "[경고] 학생 체인이 이미 끝나 있다 — 체인이 GPU2 대기·덤프 단계에 들어가기 전에 붙잡기를 바로 시작한다(경쟁 창 = 이 시작 지연)"
fi
mkdir -p "$DUMP_DIR"; echo "$(date) $0 pid $$" >> "$DUMP_DIR/$PENDING"
echo "$(date) pid $$ GPU $PAR_GPUS+$HOLD_GPU WARMUP=$WARMUP PROCS_PER_GPU=$PROCS_PER_GPU" >> "$DUMP_DIR/.parallel_launcher"
for g in $PAR_GPUS; do RESTARTS[p$g]=0; STARTED[p$g]=0; done
RESTARTS[h$HOLD_GPU]=0; STARTED[h$HOLD_GPU]=0
for g in $PAR_GPUS; do RETIRED[p$g]=0; done; RETIRED[h$HOLD_GPU]=0

while : ; do
    student_dead && stop_hard "학생 체인이 죽었다(마지막 단계 줄: $(last_stage_line))"
    # 1) 붙잡기: 학생 체인 마지막 평가가 GPU2 에 올라와 있거나(정상 경로) 이미 끝났으면
    if [ -z "$HOLD_PID" ] && [ ! -f "$DUMP_DIR/.dump_done" ] && { last_eval_on_gpu || student_done; }; then hold_start; fi
    if [ -n "$HOLD_PID" ] && ! kill -0 "$HOLD_PID" 2>/dev/null && [ ! -f "$DUMP_DIR/.dump_done" ]; then
        stop_hard "GPU$HOLD_GPU 붙잡기(pid $HOLD_PID)가 .dump_done 전에 죽었다"
    fi
    # 2) 끝난 워커 거두기
    NEW=()
    for p in "${WPIDS[@]}"; do
        if kill -0 "$p" 2>/dev/null; then NEW+=("$p"); continue; fi
        rc=0; wait "$p" || rc=$?
        g=${WGPU[$p]}; key=${WKEY[$p]}
        log "워커 pid $p GPU$g($key) 끝 rc=$rc ($(tail -n 1 "${WLOG[$p]}" | cut -c1-160))"
        [ "$rc" = 0 ] && continue
        kill -KILL -- -"$p" 2>/dev/null || true   # 남은 로더(같은 PGID) 정리
        if tail -n 200 "${WLOG[$p]}" | grep -qE "$OOM_RE"; then
            [ "$key" = "h$HOLD_GPU" ] && stop_hard "GPU$HOLD_GPU 워커 pid $p CUDA OOM (${WLOG[$p]})"
            RETIRED[$key]=1
            log "[경고][슬롯 퇴역] 빌린 GPU$g 슬롯 $key: 워커 pid $p CUDA out of memory → 이 슬롯 재기동 안 함(같은 GPU 의 다른 워커는 계속). 지운 죽은 claim: $(release_dead_claims "$p" | tr '\n' ' ')"
            continue
        fi
        if { [ "$rc" -ge 128 ] || tail -n 80 "${WLOG[$p]}" | grep -qE "$TRANSIENT_RE"; } && [ "${RESTARTS[$key]}" -lt "$MAX_RESTART" ]; then
            RESTARTS[$key]=$((RESTARTS[$key] + 1)); STARTED[$key]=$((STARTED[$key] - 1))
            log "  일시 오류·시그널 → $key 재기동 예정(${RESTARTS[$key]}/$MAX_RESTART, 죽은 claim 은 새 워커가 인수)"
        else
            stop_hard "워커 pid $p GPU$g rc=$rc — 결정적 오류(또는 재기동 한도) (${WLOG[$p]})"
        fi
    done
    WPIDS=("${NEW[@]}")
    miss=$(safe_missing) || stop_hard "남은 샤드 수 확인(n_missing) 5 회 실패 — $DUMP_DIR/launcher_errors.log"
    nret=0; for g in $PAR_GPUS; do [ "${RETIRED[p$g]}" = 1 ] && nret=$((nret + 1)); done
    if [ "$nret" = "$(wc -w <<<"$PAR_GPUS")" ] && [ "${ALL_RET_LOGGED:-0}" = 0 ]; then
        log "[경고] 빌린 GPU 슬롯이 모두 퇴역(OOM) — GPU$HOLD_GPU 슬롯(학생 체인 완료 뒤)으로만 계속"; ALL_RET_LOGGED=1
    fi
    # 3) 기동: GPU0·1·3 은 비어 있을 때 첫 기동, GPU2 는 학생 체인 완료 + 붙잡기 뒤
    if [ "$miss" != 0 ]; then
        for key in $(for g in $PAR_GPUS; do echo p$g; done) h$HOLD_GPU; do
            g=${key#?}
            [ "${RETIRED[$key]}" = 1 ] && continue
            [ "${STARTED[$key]}" -ge "$PROCS_PER_GPU" ] && continue
            if [ "$key" = "h$HOLD_GPU" ]; then
                { student_done && [ -n "$HOLD_PID" ]; } || continue
            elif [ "${STARTED[$key]}" = 0 ] && [ "${RESTARTS[$key]}" = 0 ]; then
                gpu_idle "$g" || continue
            fi
            while [ "${STARTED[$key]}" -lt "$PROCS_PER_GPU" ]; do worker_start "$g" "$key"; STARTED[$key]=$((STARTED[$key] + 1)); sleep 20; done
        done
    fi
    # 4) 끝 판정
    if [ "$miss" = 0 ] && [ "$(live_workers)" = 0 ]; then break; fi
    if [ "$miss" != 0 ] && [ "$(live_workers)" = 0 ] && student_done && [ -n "$HOLD_PID" ]; then
        # 모든 GPU 가 기동을 마쳤는데 남은 샤드가 있고 살아 있는 워커가 없다 = 남은 claim 의 소유자가 rc 0 으로 끝날 수 없으므로 비정상
        stop_hard "남은 샤드 $miss 개, 살아 있는 워커 0 — claim 상태 확인 필요"
    fi
    sleep "$POLL"
done

log "모든 샤드 생성 — 검사(tools/mcmc_sft/verify_parallel_dump_b2d.py)"
if PYTHONPATH=. $PY tools/mcmc_sft/verify_parallel_dump_b2d.py --dump "$DUMP_DIR" --out "$DUMP_DIR/verify_parallel.json" \
        > "$DUMP_DIR/verify_parallel.log" 2>&1; then
    trap - TERM INT HUP
    echo "$(date) $0 pid $$ (병렬 덤프 검사 통과)" > "$DUMP_DIR/$OWN_MARK"
    touch "$DUMP_DIR/.dump_done"
    rm -f "$DUMP_DIR/$PENDING"
    log "=== 완료: $DUMP_DIR/.dump_done (검사 $DUMP_DIR/verify_parallel.json) — 붙잡기는 스스로 놓는다 ==="
else
    { echo "$(date) 병렬 덤프 검사 실패($DUMP_DIR/verify_parallel.log)"; recovery_text; } >> "$DUMP_DIR/.parallel_stopped"   # 붙잡기 대기 전에 먼저 기록
    log "[정지 사유] 병렬 덤프 검사 실패 — .parallel_stopped 기록, 체인 표식 없음"
    # 붙잡기가 아직 없으면(학생 체인 마지막 평가 전) 시작 조건을 기다려 GPU2 를 쥔 뒤 정지(학생 체인이 죽으면 바로 정지)
    until [ -n "$HOLD_PID" ]; do
        student_dead && break
        if last_eval_on_gpu || student_done; then hold_start; else sleep "$POLL"; fi
    done
    stop_hard "병렬 덤프 검사 실패($DUMP_DIR/verify_parallel.log)"
fi
