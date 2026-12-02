#!/bin/bash
# 수정(2026-12-02): B2D GRPO = NAVSIM safe 레시피 체인(사용자 규칙 12-02 18시) — 새 파일. 설계·사전 등록 docs/b2d_grpo_navsimrecipe_20261202.md.
#   GPU=<번호>(2·3, 1 금지, 기본 3)  [SEEDS="0 1 2"]  [NEED_MIB=32000]  [CAP_MIB=115000]
#   순서(NAVSIM grpo_navsim_vz0_b32 체인과 같은 관문 순서): CPU 시험 → 엄격 적재 → 관문 덤프(G1 κ·B0·μ_ref·G0 입력, train 해시 부분집합)
#     → G0 민감도(CPU, 커널·u) → σ_ref(G2-5, B1 변형 10 step + 예열 5) → 시드 0·1·2 각 3000 step(시그널 종료만 재시도).
#   평가는 하지 않는다(사전 등록: B2D val 개방루프 1 회 = 별도 단계, 폐쇄 루프는 준비만).
#   정지: results/b2d_grpo_nr_20261202/STOP. GPU 메모리: 사용 + NEED ≤ CAP 일 때만 기동(다른 작업 건드리지 않음).
#   사본으로 실행: cp 이 파일 results/b2d_grpo_nr_20261202/run.<시각>.sh && GPU=3 setsid nohup bash … > results/b2d_grpo_nr_20261202/chain.log 2>&1 &
source /home1/irteam/data-vol1/hipad_env.sh || { echo "hipad_env.sh source 실패"; exit 1; }
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source scripts/common.sh
set -e
set -u
unset HIPAD_DAF_DETERMINISTIC
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=8 OPENBLAS_CORETYPE=SkylakeX PYTHONPATH=.
GPU=${GPU:-3}
SEEDS=${SEEDS:-"0 1 2"}
CAP_MIB=${CAP_MIB:-115000}
NEED_MIB=${NEED_MIB:-32000}
MAX_RETRY=${MAX_RETRY:-2}
case "$GPU" in 2|3) ;; *) die "GPU$GPU — 2·3 만(1 금지)" ;; esac
export CUDA_VISIBLE_DEVICES=$GPU B2D_NR_GPU=$GPU
MCFG=configs/b2d/v2_teacher/stage2/mcmc_sft/sft_mcmc.py
INIT=results/hipad_b2d_laq_v2_teacher_stage3_sft_mcmc_s0/iter_35212_ema.pth
GC=configs/b2d/v2_teacher/grpo_nr_20261202
TL=tools/b2d/grpo_nr/train_loop_nr.py
GATE_SELECT="hash_mod:20:0"     # 기존 B2D 관문과 같은 train 부분집합
GATE_MAX_FRAMES=4000
RD=results/b2d_grpo_nr_20261202
GATES=$RD/gates
mkdir -p "$RD" "$GATES"
exec 7>"$RD/.chain.lock"; flock -n 7 || die "체인이 이미 실행 중($RD/.chain.lock)"
log "=== B2D GRPO(NAVSIM 레시피) GPU$GPU SEEDS=\"$SEEDS\" INIT=$INIT ==="
for f in "$MCFG" "$INIT" "$TL" "$GC/full_s0.py" "$GC/b1_s0.py"; do [ -e "$f" ] || die "없음: $f"; done
stop_check() { [ ! -e "$RD/STOP" ] || die "STOP 파일($RD/STOP) — 정지"; }
if [ ! -f "$RD/.cputest_ok" ]; then
    CUDA_VISIBLE_DEVICES="" $PY tools/b2d/grpo_nr/tests/test_nr_cpu.py > "$RD/cputest.log" 2>&1 || die "CPU 시험 실패($RD/cputest.log)"
    touch "$RD/.cputest_ok"
fi
CUDA_VISIBLE_DEVICES="" $PY tools/navsim/grpo/check_load.py --config "$MCFG" --ckpt "$INIT" > /dev/null || die "엄격 적재 실패"

gpu_room() {
    local used
    used=$(nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader,nounits) || die "nvidia-smi 실패"
    [ $((used + NEED_MIB)) -le "$CAP_MIB" ] && return 0
    log "  GPU$GPU 사용 ${used} MiB + 필요 ${NEED_MIB} > 상한 ${CAP_MIB} — 10분 뒤 재확인"; return 1
}
launch_gate() {
    while : ; do
        stop_check
        exec 6>"results/.gpu${GPU}_b2d_nr_launch.lock"
        flock 6
        if gpu_room; then return 0; fi
        exec 6>&-
        sleep 600
    done
}
run_job() {   # $1 로그 접두, 나머지 명령 — 시그널 종료(rc ≥ 128)만 재시도
    local pre=$1; shift
    local try=0 rc lg TP
    while : ; do
        launch_gate
        lg="${pre}_try${try}_$(date +%m%d_%H%M%S).log"
        log "기동 GPU$GPU try $try → $lg"
        rc=0
        setsid "$@" > "$lg" 2>&1 < /dev/null 6>&- 7>&- &
        TP=$!
        sleep 180; exec 6>&-
        wait $TP || rc=$?
        kill -TERM -- -$TP 2>/dev/null || true; sleep 5; kill -KILL -- -$TP 2>/dev/null || true
        [ "$rc" = 0 ] && return 0
        [ "$rc" = 3 ] && return 3
        [ "$rc" -ge 128 ] || die "실패 rc=$rc — 결정적 실패로 보고 정지($lg)"
        try=$((try + 1)); [ $try -gt "$MAX_RETRY" ] && die "재시도 초과($lg)"
        log "시그널 종료 rc=$rc → 60초 뒤 재개"; sleep 60
    done
}

# 1) 관문 덤프: G1(var_frac ≥ 0.25 ∧ comfort_inc ≤ 0.05 인 가장 작은 κ) · B0 · μ_ref · G0 입력
if [ ! -f "$GATES/DONE" ]; then
    run_job "$GATES/gate_dump" $PY $TL $GC/full_s0.py --model-config "$MCFG" --init-ckpt "$INIT" --work-dir "$GATES/dump_wd" \
        --gate-dump "$GATES" --scene-select "$GATE_SELECT" --gate-max-frames $GATE_MAX_FRAMES --no-resume || die "관문 덤프 실패"
fi
$PY -c "import json,sys;d=json.load(open('$GATES/g1.json'));sys.exit(0 if d['decision']=='go' else 1)" || die "G1 no-go — 학습하지 않음"
# 2) G0 민감도(CPU)
if [ ! -f "$GATES/g0_kernel.json" ]; then
    stop_check
    CUDA_VISIBLE_DEVICES="" $PY tools/b2d/grpo_nr/b2d_sensitivity_nr.py --gates "$GATES" --workers 16 > "$GATES/g0.log" 2>&1 || die "G0 실패($GATES/g0.log)"
fi
# 3) σ_ref (G2-5, B1 변형 — NAVSIM 과 같은 측정 변형)
if [ ! -f "$GATES/sigma_ref.json" ]; then
    run_job "$GATES/sigma" $PY $TL $GC/b1_s0.py --model-config "$MCFG" --init-ckpt "$INIT" --work-dir "$GATES/sigma_wd" \
        --gates-dir "$GATES" --measure-sigma-ref 10 --no-b0 --no-mu-ref --no-resume || die "σ_ref 측정 실패"
    cp "$GATES/sigma_wd/sigma_ref.json" "$GATES/sigma_ref.json.tmp" && mv "$GATES/sigma_ref.json.tmp" "$GATES/sigma_ref.json"
fi
log "관문: κ $($PY -c "import json;print(json.load(open('$GATES/g1.json'))['kappa'])") σ_ref $($PY -c "import json;print(json.load(open('$GATES/sigma_ref.json'))['sigma_ref'])")"
# 4) 시드
for s in $SEEDS; do
    wd=$RD/runs/s$s
    mkdir -p "$wd"
    if [ -f "$wd/DONE" ] || [ -f "$wd/G3_STOP.json" ]; then log "s$s 이미 끝"; continue; fi
    rc=0
    run_job "$wd/train" $PY $TL $GC/full_s$s.py --model-config "$MCFG" --init-ckpt "$INIT" --work-dir "$wd" --gates-dir "$GATES" || rc=$?
    [ "$rc" = 3 ] && log "s$s: G3 중단(기록, 중단 시점 EMA 보존)"
    [ -f "$wd/final_ema.pth" ] || die "$wd/final_ema.pth 없음(rc=$rc)"
    log "s$s 학습 끝: $wd/final_ema.pth"
done
log "=== 완료: $(for s in $SEEDS; do printf '%s ' $RD/runs/s$s/final_ema.pth; done) ==="
