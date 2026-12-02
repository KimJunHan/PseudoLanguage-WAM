#!/bin/bash
# 수정(2026-12-01): 사용자 결정 "지도 개선 후보 R2 + R1 + C1 모두 진행(순서 R2 → R1 → C1)" — 새 파일. 사전 등록 docs/nusc_map_gap_audit_20261201.md §7.
#   GPU2 단독(CUDA_VISIBLE_DEVICES=2 고정). GPU0·GPU1(B2D CARLA)·GPU3(B2D 둘째 줄 예정) 쓰지 않는다.
#   대기: GPU2 의 nuScenes 2단계 체인(results/nusc_dn_g6_20261201, scripts/nuscenes/dn_g6_isolation_chain_20261201*)이 살아 있거나
#         GPU2 에 이 관문 밖의 연산 프로세스가 있으면 GPU 작업을 시작하지 않고 10 분마다 다시 본다.
#   보호: STOP 파일 = 새 단계를 시작하지 않음(진행 중 학습은 끝까지), STOP_NOW = 이 관문 프로세스 전부 종료.
#         B2D 로그에 VK_ERROR_DEVICE_LOST 가 새로 생기면 이 관문 프로세스 전부 종료. GPU2 에 CarlaUE4 가 뜨면 종료.
#   순서: CPU 시험 → (대기) → GPU 스모크(학습 7 config × 2 optimizer step, R1/C1 배선 동치 추론 검사) →
#         1단계 B × 3 시드 → R2(2단계 6k: B2·R2 × 3 시드) → 판정 R2 → R1 × 3 시드 → 판정 R1 → C1(G·G-shuf·G-off × 3 시드) → 판정 C1.
#   실패는 그 자리에서 멈춘다(건너뛰기·무시 없음). 학습은 scripts/common.sh run_train(비수치 장애만 재개). 실행은 사본으로.
source /home1/irteam/data-vol1/hipad_env.sh || { echo "hipad_env.sh 실패"; exit 1; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2
cd /home1/irteam/data-vol1/src/HiP-AD_refactor || exit 1
source scripts/common.sh
set -o pipefail
R=results/nusc_map_gap_gate_20261201
G=configs/nuscenes/dn_final/map_gap_gate
TE2=configs/nuscenes/v2_teacher/stage2/test_e3_nuim.py
IT1=7908; IT2=6000
SEEDS=${SEEDS:-"0 1 2"}
NEED1=${NEED1:-40}; NEED2=${NEED2:-24}; NEEDI=${NEEDI:-16}   # GiB, 1단계 관문 실측 35 GB/갈래, 2단계 ≈ 20 GB, 추론 여유
export MAPGAP_RUN=$R     # 이 관문 프로세스 표시(자식에게 상속 — 남의 GPU2 프로세스와 구분)
mkdir -p "$R"
exec 7>"$R/.lock"; flock -n 7 || die "이미 실행 중"
LOG=$R/run.log
L() { log "$*" | tee -a "$LOG"; }
check_gpu
[ "$CUDA_VISIBLE_DEVICES" = 2 ] || die "GPU2 전용"
U2=$(nvidia-smi -i 2 --query-gpu=uuid --format=csv,noheader)
FOLDLOGS="results/b2d_closedloop_220_20261124 evaluation/b2d_grpo_full_s0_b2d220_foldA evaluation/b2d_grpo_full_s0_b2d220_foldB"
devlost() { grep -rl --include="*.log" "VK_ERROR_DEVICE_LOST" $FOLDLOGS evaluation/b2d_* 2>/dev/null | sort -u | wc -l; }
DL0=$(devlost)
ours() { for p in $(pgrep -u "$(id -u)"); do tr '\0' '\n' < /proc/$p/environ 2>/dev/null | grep -qx "MAPGAP_RUN=$R" && echo $p; done; }
kill_ours() { local me=$$; for p in $(ours); do [ "$p" != "$me" ] && kill "$p" 2>/dev/null; done; }
foreign_on_gpu2() {   # GPU2 연산 프로세스 중 이 관문 것이 아닌 것의 수
    local n=0 p
    for p in $(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | grep "$U2" | awk -F', ' '{print $2}'); do
        tr '\0' '\n' < /proc/$p/environ 2>/dev/null | grep -qx "MAPGAP_RUN=$R" || n=$((n + 1))
    done; echo $n; }
guard() {   # 0 = 계속, 그 밖 = 멈춤(이미 정리함)
    [ -f "$R/STOP_NOW" ] && { L "STOP_NOW → 이 관문 프로세스 종료"; kill_ours; exit 3; }
    local n; n=$(devlost)
    [ "$n" -gt "$DL0" ] && { L "B2D 로그에 새 VK_ERROR_DEVICE_LOST($DL0→$n) → 이 관문 프로세스 종료"; kill_ours; exit 4; }
    pgrep -f "CarlaUE4.*graphicsadapter=2" > /dev/null && { L "GPU2 에 CarlaUE4 → 이 관문 프로세스 종료"; kill_ours; exit 5; }
    return 0; }
soft_stop() { [ -f "$R/STOP" ] && { L "STOP 파일 → 새 단계 시작 안 함(진행 중 작업 끝난 뒤 종료)"; return 0; }; return 1; }
wait_free() {   # g6 체인·남의 GPU2 프로세스가 없을 때까지
    while : ; do
        guard
        local c f; c=$(pgrep -f "dn_g6_isolation_chain_20261201" | wc -l); f=$(foreign_on_gpu2)
        [ "$c" = 0 ] && [ "$f" = 0 ] && return 0
        L "GPU2 대기: g6 체인 프로세스 $c, 다른 GPU2 연산 프로세스 $f → 10분 뒤 다시 확인"; sleep 600
    done; }
wait_bg() {   # wait_bg pid... — 끝날 때까지 1분마다 guard, 하나라도 실패하면 1
    local rc=0 p
    while : ; do
        local alive=0; for p in "$@"; do kill -0 "$p" 2>/dev/null && alive=1; done
        [ $alive = 0 ] && break
        sleep 60; guard
    done
    for p in "$@"; do wait "$p" || rc=1; done; return $rc; }
mem_ok() { wait_free; wait_gpu "$1" "$2"; }

loss_check() {   # loss_check <wd> <n_iter>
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

# ------------------------------------------------------------------ 0. CPU 시험(GPU 0 개)
L "=== 지도 격차 관문(R2 → R1 → C1) 시작 pid $$, SEEDS=[$SEEDS], DEVICE_LOST 기준 $DL0 ==="
for f in $G/s1_B.py $G/s1_R1.py $G/s1_G.py $G/s1_Gshuf.py $G/s1_Goff.py $G/s2_B.py $G/s2_R2.py $G/test_s1_B.py $G/test_s1_R1.py \
         $G/test_s1_G.py $G/test_s1_Gshuf.py $G/test_s1_Goff.py $TE2 $R/teacher_derangement_s20261201.json tools/map_gap/decide.py; do
    [ -f "$f" ] || die "없음: $f"
done
if [ ! -f "$R/CPU_TESTS_OK" ]; then
    CUDA_VISIBLE_DEVICES="" $PY tools/map_gap/cpu_tests.py > "$R/cpu_tests.log" 2>&1 || die "CPU 시험 실패($R/cpu_tests.log)"
    touch "$R/CPU_TESTS_OK"
fi
L "CPU 시험 통과($(grep -c '^\[통과\]' $R/cpu_tests.log) 항목)"

# ------------------------------------------------------------------ 1. GPU 스모크
SM=$R/smoke
smoke() {   # smoke <name> <cfg> <iters> [cfg-options...]
    local n=$1 cfg=$2 it=$3; shift 3
    local wd=$SM/$n
    [ -f "$wd/SMOKE_OK" ] && return 0
    rm -rf "$wd"; mkdir -p "$wd"
    mem_ok "$NEED1" "스모크 $n"
    L "스모크 $n: $cfg $it iter"
    $PY tools/train.py "$cfg" --no-validate --work-dir "$wd" --seed 0 \
        --cfg-options runner.max_iters=$it checkpoint_config.interval=$it log_config.interval=1 "$@" > "$wd/stdout.log" 2>&1 &
    wait_bg $! || die "스모크 $n 학습 실패($wd/stdout.log)"
    [ -f "$wd/iter_$it.pth" ] || die "스모크 $n 체크포인트 없음"
    loss_check "$wd" "$it" >> "$LOG" 2>&1 || die "스모크 $n 손실 검사 실패"
    touch "$wd/SMOKE_OK"; L "$(grep "\[OK\] $wd" "$LOG" | tail -1)"; }
if [ ! -f "$SM/ALL_OK" ]; then
    soft_stop && exit 0
    for a in B R1 G Gshuf Goff; do smoke s1_$a $G/s1_$a.py 8; done
    # 배선 동치: R1-0 은 B 와 비트 동일, G-0 은 커널 차이만
    CUDA_VISIBLE_DEVICES="" $PY tools/map_gap/gpu_equiv.py mk $SM/s1_B/iter_8.pth $SM/s1_R1/iter_8.pth $SM/s1_G/iter_8.pth $SM/equiv >> "$LOG" 2>&1 \
        || die "동치 체크포인트 생성 실패"
    for x in "B:$G/test_s1_B.py:$SM/s1_B/iter_8.pth" "R1zero:$G/test_s1_R1.py:$SM/equiv/R1zero.pth" "Gzero:$G/test_s1_G.py:$SM/equiv/Gzero.pth"; do
        IFS=: read n cfg ck <<< "$x"
        [ -f "$SM/equiv/inf_$n/results.pkl" ] && continue
        mem_ok "$NEEDI" "동치 추론 $n"
        HIPAD_DAF_DETERMINISTIC=1 $PY tools/nusc_trainsub_eval.py infer "$cfg" "$ck" --out "$SM/equiv/inf_$n" --max_samples 24 \
            > "$SM/equiv/inf_$n.log" 2>&1 || die "동치 추론 $n 실패($SM/equiv/inf_$n.log)"
    done
    $PY tools/map_gap/gpu_equiv.py cmp $SM/equiv/inf_B/results.pkl $SM/equiv/inf_R1zero/results.pkl --exact >> "$LOG" 2>&1 \
        || die "R1 배선 검사 실패(out_proj 0 인데 B 와 다름) — $LOG"
    $PY tools/map_gap/gpu_equiv.py cmp $SM/equiv/inf_B/results.pkl $SM/equiv/inf_Gzero/results.pkl --tol 0.05 >> "$LOG" 2>&1 \
        || die "C1 배선 검사 실패(τ 0 인데 B 와 커널 차이 이상으로 다름) — $LOG"
    smoke s2_B $G/s2_B.py 12 load_from=$SM/s1_B/iter_8.pth
    smoke s2_R2 $G/s2_R2.py 12 load_from=$SM/s1_B/iter_8.pth custom_hooks.0.ref_checkpoint=$SM/s1_B/iter_8.pth
    grep -q "동결 텐서 .* 기준과 비트 동일" $SM/s2_R2/*.log || die "R2 스모크: 동결 검사 기록 없음"
    touch "$SM/ALL_OK"
fi
L "GPU 스모크 통과"

# ------------------------------------------------------------------ 공용: 학습 + 추론 + CPU 평가(하위 셸)
s1_arm() {   # s1_arm <arm> <seed>  (arm ∈ B R1 G Gshuf Goff)
    local a=$1 s=$2 wd=$R/train_s1_$1_s$2 ev=$R/eval_s1_$1_s$2
    if [ ! -f "$wd/iter_$IT1.pth" ]; then
        run_train "$G/s1_$a.py" "$wd" --seed "$s" || { L "s1_$a s$s 학습 실패"; return 1; }
        [ -f "$wd/iter_$IT1.pth" ] || { L "s1_$a s$s: iter_$IT1.pth 없음"; return 1; }
    fi
    if [ ! -f "$ev/summary.json" ]; then
        mem_ok "$NEEDI" "추론 s1_$a s$s"
        HIPAD_DAF_DETERMINISTIC=1 $PY tools/nusc_trainsub_eval.py infer "$G/test_s1_$a.py" "$wd/iter_$IT1.pth" --out "$ev" --scene_stride 4 \
            || { L "s1_$a s$s 추론 실패"; return 1; }
        CUDA_VISIBLE_DEVICES="" $PY tools/nusc_trainsub_eval.py eval --out "$ev" || { L "s1_$a s$s 평가 실패"; return 1; }
    fi
    L "s1_$a s$s 완료: map $(python3 -c "import json;print(round(json.load(open('$ev/summary.json'))['map_mAP'],4))")"; }
s2_arm() {   # s2_arm <B|R2> <seed>
    local a=$1 s=$2 wd=$R/train_s2_$1_s$2 ev=$R/eval_s2_$1_s$2 ck=$R/train_s1_B_s$2/iter_$IT1.pth
    [ -f "$ck" ] || { L "s2_$a s$s: 시작 가중치 없음 $ck"; return 1; }
    local opts=(load_from="$ck")
    [ "$a" = R2 ] && opts+=(custom_hooks.0.ref_checkpoint="$ck")
    if [ ! -f "$wd/iter_$IT2.pth" ] || [ ! -f "$wd/ema_iter_$IT2.pth" ]; then
        run_train "$G/s2_$a.py" "$wd" --seed "$s" --cfg-options "${opts[@]}" || { L "s2_$a s$s 학습 실패"; return 1; }
        [ -f "$wd/iter_$IT2.pth" ] && [ -f "$wd/ema_iter_$IT2.pth" ] || { L "s2_$a s$s: iter/ema 없음"; return 1; }
    fi
    [ -f "$wd/iter_${IT2}_ema.pth" ] || CUDA_VISIBLE_DEVICES="" $PY tools/ema_to_ckpt.py "$wd" $IT2 --config "$TE2" || { L "s2_$a s$s EMA 변환 실패"; return 1; }
    if [ ! -f "$ev/summary.json" ]; then
        mem_ok "$NEEDI" "추론 s2_$a s$s"
        HIPAD_DAF_DETERMINISTIC=1 $PY tools/nusc_trainsub_eval.py infer "$TE2" "$wd/iter_${IT2}_ema.pth" --out "$ev" --scene_stride 4 \
            || { L "s2_$a s$s 추론 실패"; return 1; }
        CUDA_VISIBLE_DEVICES="" $PY tools/nusc_trainsub_eval.py eval --out "$ev" || { L "s2_$a s$s 평가 실패"; return 1; }
    fi
    L "s2_$a s$s 완료: map $(python3 -c "import json;print(round(json.load(open('$ev/summary.json'))['map_mAP'],4))")"; }
batch() {   # batch <fn> <need GiB> <arm:seed>... — 함께 띄우고(180 초 간격) 모두 끝날 때까지 기다린다
    local fn=$1 need=$2; shift 2
    local pids=() x
    for x in "$@"; do
        soft_stop && break
        mem_ok "$need" "$fn $x"
        ( $fn "${x%%:*}" "${x##*:}" ) >> "$R/${fn}_${x%%:*}_s${x##*:}.log" 2>&1 &
        pids+=($!); L "$fn $x 시작(PID $!, 로그 $R/${fn}_${x%%:*}_s${x##*:}.log)"
        sleep 180
    done
    [ ${#pids[@]} -gt 0 ] || return 0
    wait_bg "${pids[@]}"; }
done_all() { local p=$1 a=$2 s; for s in $SEEDS; do [ -f "$R/eval_${p}_${a}_s$s/summary.json" ] || return 1; done; return 0; }

# ------------------------------------------------------------------ 2. 1단계 B(모든 후보의 기준) → R2
done_all s1 B || { batch s1_arm "$NEED1" $(for s in $SEEDS; do echo B:$s; done) || die "1단계 B 실패"; }
soft_stop && exit 0
done_all s1 B || die "1단계 B 결과 불완전"
done_all s2 B && done_all s2 R2 || { batch s2_arm "$NEED2" $(for s in $SEEDS; do echo B:$s R2:$s; done) || die "R2 관문 실패"; }
soft_stop && exit 0
done_all s2 B && done_all s2 R2 || die "R2 결과 불완전"
CUDA_VISIBLE_DEVICES="" $PY tools/map_gap/decide.py R2 2>&1 | tee -a "$LOG" || die "R2 판정 실패"
soft_stop && exit 0

# ------------------------------------------------------------------ 3. R1
done_all s1 R1 || { batch s1_arm "$NEED1" $(for s in $SEEDS; do echo R1:$s; done) || die "R1 관문 실패"; }
soft_stop && exit 0
done_all s1 R1 || die "R1 결과 불완전"
CUDA_VISIBLE_DEVICES="" $PY tools/map_gap/decide.py R1 2>&1 | tee -a "$LOG" || die "R1 판정 실패"
soft_stop && exit 0

# ------------------------------------------------------------------ 4. C1(시드마다 G·G-shuf·G-off 함께 — 같은 시드 갈래가 같은 GPU 조건)
for s in $SEEDS; do
    [ -f "$R/eval_s1_G_s$s/summary.json" ] && [ -f "$R/eval_s1_Gshuf_s$s/summary.json" ] && [ -f "$R/eval_s1_Goff_s$s/summary.json" ] && continue
    soft_stop && exit 0
    batch s1_arm "$NEED1" G:$s Gshuf:$s Goff:$s || die "C1 관문 시드 $s 실패"
done
soft_stop && exit 0
for a in G Gshuf Goff; do done_all s1 $a || die "C1 결과 불완전($a)"; done
CUDA_VISIBLE_DEVICES="" $PY tools/map_gap/decide.py C1 2>&1 | tee -a "$LOG" || die "C1 판정 실패"
L "=== 지도 격차 관문 끝 — $R/verdict_{R2,R1,C1}.json ==="
