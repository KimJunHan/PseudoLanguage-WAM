#!/bin/bash
# 수정(2026-12-01 19시): 사용자 결정 "마감 12-04, 지도 관문 축소 — 가장 싼 R2 부터, R1·C1 은 R2 결과를 보고 정함" — 새 파일.
#   바탕 = scripts/nuscenes/map_gap_gate_gpu2_20261201.sh(원본·실행 사본은 고치지 않음). 사전 등록 docs/nusc_map_gap_audit_20261201.md §7(§7.8 변경 기록).
#   원본과 다른 점(판정 규칙·config·시드·iter 는 같음):
#     1) R2 에 필요한 것만: GPU 스모크 s1_B·s2_B·s2_R2 → 1단계 B × 3 시드 → 2단계 B2·R2 × 3 시드 → decide.py R2. R1·C1 스모크·학습은 하지 않음
#        (나중에 R1·C1 을 돌릴 때 원본 스크립트의 스모크가 s1_R1·s1_G·… 와 배선 동치 검사를 그대로 한다 — 표식 SMOKE_OK 는 config 별).
#     2) GPU2 독점 대기를 없앤다(사용자: 메모리 여유가 있으면 한 GPU 에 함께). 대신 새 GPU 작업은 여유 ≥ 필요량 + 예비(RESERVE_GB,
#        g6 체인이 살아 있는 동안 그 체인의 다음 단계 몫)일 때만, 한 번에 하나씩(잠금 + 240 초 간격) 띄운다.
#     3) 시드별 사슬: s1_B s → (s2_B s, s2_R2 s). 끝난 시드부터 2단계로 넘어간다(같은 시드 B2·R2 는 같은 시작 가중치).
#   보호(원본과 같음): STOP = 새 작업 시작 안 함, STOP_NOW = 이 관문 프로세스 종료, 새 VK_ERROR_DEVICE_LOST / GPU2 의 CarlaUE4 → 종료.
#   실패는 그 자리에서 멈춘다(건너뛰기·무시 없음). 실행은 사본(*.run_<시각>.sh)으로.
source /home1/irteam/data-vol1/hipad_env.sh || { echo "hipad_env.sh 실패"; exit 1; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2
cd /home1/irteam/data-vol1/src/HiP-AD_refactor || exit 1
source scripts/common.sh
set -o pipefail
R=results/nusc_map_gap_gate_20261201
G=configs/nuscenes/dn_final/map_gap_gate
TE2=configs/nuscenes/v2_teacher/stage2/test_e3_nuim.py
IT1=7908; IT2=6000
SEEDS="0 1 2"
NEED1=${NEED1:-40}; NEED2=${NEED2:-24}; NEEDI=${NEEDI:-16}   # GiB(원본과 같음)
RESERVE_GB=${RESERVE_GB:-30}                                  # g6 체인 NEED2/NEED3/NEEDE = 30
export MAPGAP_RUN=$R
mkdir -p "$R"
exec 7>"$R/.lock"; flock -n 7 || die "이미 실행 중"
LOG=$R/run.log
L() { log "$*" | tee -a "$LOG"; }
check_gpu
[ "$CUDA_VISIBLE_DEVICES" = 2 ] || die "GPU2 전용"
FOLDLOGS="results/b2d_closedloop_220_20261124 evaluation/b2d_grpo_full_s0_b2d220_foldA evaluation/b2d_grpo_full_s0_b2d220_foldB"
devlost() { grep -rl --include="*.log" "VK_ERROR_DEVICE_LOST" $FOLDLOGS evaluation/b2d_* 2>/dev/null | sort -u | wc -l; }
DL0=$(devlost)
ours() { for p in $(pgrep -u "$(id -u)"); do tr '\0' '\n' < /proc/$p/environ 2>/dev/null | grep -qx "MAPGAP_RUN=$R" && echo $p; done; }
kill_ours() { local me=$$; for p in $(ours); do [ "$p" != "$me" ] && kill "$p" 2>/dev/null; done; }
guard() {
    [ -f "$R/STOP_NOW" ] && { L "STOP_NOW → 이 관문 프로세스 종료"; kill_ours; exit 3; }
    local n; n=$(devlost)
    [ "$n" -gt "$DL0" ] && { L "B2D 로그에 새 VK_ERROR_DEVICE_LOST($DL0→$n) → 이 관문 프로세스 종료"; kill_ours; exit 4; }
    pgrep -f "CarlaUE4.*graphicsadapter=2( |$)" > /dev/null && { L "GPU2 에 CarlaUE4 → 이 관문 프로세스 종료"; kill_ours; exit 5; }
    return 0; }
soft_stop() { [ -f "$R/STOP" ] && { L "STOP 파일 → 새 작업 시작 안 함"; return 0; }; return 1; }
free_gb() { echo $(( $(nvidia-smi -i 2 --query-gpu=memory.free --format=csv,noheader,nounits | head -1) / 1024 )); }
mem_ok() {   # mem_ok <need GiB> <설명> — 여유 ≥ need + (g6 체인이 살아 있으면 RESERVE_GB)
    local need=$1 what=$2 f r
    while : ; do
        guard
        r=0; pgrep -f "dn_g6_isolation_chain_20261201" > /dev/null && r=$RESERVE_GB
        f=$(free_gb)
        [ "$f" -ge $((need + r)) ] && { L "$what: GPU2 여유 ${f} GiB ≥ ${need}+예비 ${r} → 시작"; return 0; }
        L "$what: GPU2 여유 ${f} GiB < ${need}+예비 ${r} → 5분 뒤 다시 확인"; sleep 300
    done; }
gated() {   # gated <need> <설명> <명령...> — 잠금 안에서 메모리 확인 → 시작 → 240 초 뒤 잠금 해제 → 끝날 때까지 대기
    local need=$1 what=$2; shift 2
    soft_stop && return 9
    exec 8>"$R/.launch.lock"; flock 8
    mem_ok "$need" "$what"
    "$@" 8>&- &
    local p=$!
    sleep 240; flock -u 8; exec 8>&-
    while kill -0 $p 2>/dev/null; do sleep 60; guard; done
    wait $p; }

loss_check() {
    $PY - "$1" "$2" <<'PYEOF'
import glob, json, math, sys
wd, it = sys.argv[1], int(sys.argv[2])
rows = [json.loads(l) for f in glob.glob(f"{wd}/*.log.json") for l in open(f) if '"mode": "train"' in l]
assert len(rows) >= it, (len(rows), it)
for r in rows:
    for k, v in r.items():
        if "loss" in k and isinstance(v, (int, float)):
            assert math.isfinite(v), (k, v, r["iter"])
print(f"[OK] {wd}: train 기록 {len(rows)}, 손실 유한, 최대 메모리 {max(r.get('memory', 0) for r in rows)} MiB, loss {rows[-1].get('loss')}")
PYEOF
}

L "=== 지도 격차 관문 R2 전용(R1·C1 미룸) 시작 pid $$, DEVICE_LOST 기준 $DL0, 예비 ${RESERVE_GB} GiB ==="
for f in $G/s1_B.py $G/s2_B.py $G/s2_R2.py $G/test_s1_B.py $TE2 tools/map_gap/decide.py; do [ -f "$f" ] || die "없음: $f"; done
[ -f "$R/CPU_TESTS_OK" ] || die "CPU 시험 표식 없음(원본 스크립트 0 단계)"
L "CPU 시험 통과 기록 있음($(grep -c '^\[통과\]' $R/cpu_tests.log) 항목)"

# ------------------------------------------------------------------ 1. GPU 스모크(R2 경로만)
SM=$R/smoke
smoke() {
    local n=$1 cfg=$2 it=$3; shift 3
    local wd=$SM/$n
    [ -f "$wd/SMOKE_OK" ] && return 0
    rm -rf "$wd"; mkdir -p "$wd"
    L "스모크 $n: $cfg $it iter"
    gated "$NEED1" "스모크 $n" $PY tools/train.py "$cfg" --no-validate --work-dir "$wd" --seed 0 \
        --cfg-options runner.max_iters=$it checkpoint_config.interval=$it log_config.interval=1 "$@" > "$wd/stdout.log" 2>&1 \
        || die "스모크 $n 학습 실패($wd/stdout.log)"
    [ -f "$wd/iter_$it.pth" ] || die "스모크 $n 체크포인트 없음"
    loss_check "$wd" "$it" >> "$LOG" 2>&1 || die "스모크 $n 손실 검사 실패"
    touch "$wd/SMOKE_OK"; L "$(grep "\[OK\] $wd" "$LOG" | tail -1)"; }
if [ ! -f "$SM/R2_PATH_OK" ]; then
    soft_stop && exit 0
    smoke s1_B $G/s1_B.py 8
    smoke s2_B $G/s2_B.py 12 load_from=$SM/s1_B/iter_8.pth
    smoke s2_R2 $G/s2_R2.py 12 load_from=$SM/s1_B/iter_8.pth custom_hooks.0.ref_checkpoint=$SM/s1_B/iter_8.pth
    grep -q "동결 텐서 .* 기준과 비트 동일" $SM/s2_R2/*.log || die "R2 스모크: 동결 검사 기록 없음"
    touch "$SM/R2_PATH_OK"
fi
L "GPU 스모크(R2 경로) 통과"

# ------------------------------------------------------------------ 2. 시드별 사슬
s1_B() {   # s1_B <seed>
    local s=$1 wd=$R/train_s1_B_s$1 ev=$R/eval_s1_B_s$1
    if [ ! -f "$wd/iter_$IT1.pth" ]; then
        gated "$NEED1" "학습 s1_B s$s" run_train "$G/s1_B.py" "$wd" --seed "$s" || { L "s1_B s$s 학습 실패"; return 1; }
        [ -f "$wd/iter_$IT1.pth" ] || { L "s1_B s$s: iter_$IT1.pth 없음"; return 1; }
    fi
    if [ ! -f "$ev/summary.json" ]; then
        gated "$NEEDI" "추론 s1_B s$s" env HIPAD_DAF_DETERMINISTIC=1 $PY tools/nusc_trainsub_eval.py infer "$G/test_s1_B.py" "$wd/iter_$IT1.pth" \
            --out "$ev" --scene_stride 4 || { L "s1_B s$s 추론 실패"; return 1; }
        CUDA_VISIBLE_DEVICES="" $PY tools/nusc_trainsub_eval.py eval --out "$ev" || { L "s1_B s$s 평가 실패"; return 1; }
    fi
    L "s1_B s$s 완료: map $(python3 -c "import json;print(round(json.load(open('$ev/summary.json'))['map_mAP'],4))")"; }
s2_arm() {   # s2_arm <B|R2> <seed>
    local a=$1 s=$2 wd=$R/train_s2_$1_s$2 ev=$R/eval_s2_$1_s$2 ck=$R/train_s1_B_s$2/iter_$IT1.pth
    [ -f "$ck" ] || { L "s2_$a s$s: 시작 가중치 없음 $ck"; return 1; }
    local opts=(load_from="$ck")
    [ "$a" = R2 ] && opts+=(custom_hooks.0.ref_checkpoint="$ck")
    if [ ! -f "$wd/iter_$IT2.pth" ] || [ ! -f "$wd/ema_iter_$IT2.pth" ]; then
        gated "$NEED2" "학습 s2_$a s$s" run_train "$G/s2_$a.py" "$wd" --seed "$s" --cfg-options "${opts[@]}" || { L "s2_$a s$s 학습 실패"; return 1; }
        [ -f "$wd/iter_$IT2.pth" ] && [ -f "$wd/ema_iter_$IT2.pth" ] || { L "s2_$a s$s: iter/ema 없음"; return 1; }
    fi
    [ -f "$wd/iter_${IT2}_ema.pth" ] || CUDA_VISIBLE_DEVICES="" $PY tools/ema_to_ckpt.py "$wd" $IT2 --config "$TE2" || { L "s2_$a s$s EMA 변환 실패"; return 1; }
    if [ ! -f "$ev/summary.json" ]; then
        gated "$NEEDI" "추론 s2_$a s$s" env HIPAD_DAF_DETERMINISTIC=1 $PY tools/nusc_trainsub_eval.py infer "$TE2" "$wd/iter_${IT2}_ema.pth" \
            --out "$ev" --scene_stride 4 || { L "s2_$a s$s 추론 실패"; return 1; }
        CUDA_VISIBLE_DEVICES="" $PY tools/nusc_trainsub_eval.py eval --out "$ev" || { L "s2_$a s$s 평가 실패"; return 1; }
    fi
    L "s2_$a s$s 완료: map $(python3 -c "import json;print(round(json.load(open('$ev/summary.json'))['map_mAP'],4))")"; }
seed_chain() {   # seed_chain <seed>
    local s=$1
    s1_B "$s" || return 1
    soft_stop && return 0
    ( s2_arm B "$s" ) >> "$R/s2_arm_B_s$s.log" 2>&1 &
    local pb=$!
    sleep 60
    ( s2_arm R2 "$s" ) >> "$R/s2_arm_R2_s$s.log" 2>&1 &
    local pr=$!
    local rc=0; wait $pb || rc=1; wait $pr || rc=1; return $rc; }

PIDS=()
for s in $SEEDS; do
    soft_stop && break
    ( seed_chain "$s" ) >> "$R/seed_chain_s$s.log" 2>&1 &
    PIDS+=($!); L "시드 $s 사슬 시작(PID $!, 로그 $R/seed_chain_s$s.log)"
    sleep 300
done
RC=0
while : ; do
    alive=0; for p in "${PIDS[@]}"; do kill -0 "$p" 2>/dev/null && alive=1; done
    [ $alive = 0 ] && break
    sleep 120; guard
done
for p in "${PIDS[@]}"; do wait "$p" || RC=1; done
[ $RC = 0 ] || die "R2 관문 사슬 실패 — $R/seed_chain_s*.log, $R/s2_arm_*.log"
soft_stop && exit 0
for s in $SEEDS; do for a in s1_B s2_B s2_R2; do [ -f "$R/eval_${a}_s$s/summary.json" ] || die "R2 결과 불완전($a s$s)"; done; done
CUDA_VISIBLE_DEVICES="" $PY tools/map_gap/decide.py R2 2>&1 | tee -a "$LOG" || die "R2 판정 실패"
L "=== R2 관문 끝 — $R/verdict_R2.json. R1·C1 은 사용자 결정 뒤 ==="
