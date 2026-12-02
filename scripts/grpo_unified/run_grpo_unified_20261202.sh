#!/bin/bash
# 수정(2026-12-02): 통일 GRPO 학습 체인(NAVSIM·B2D 같은 레시피, 사용자 승인 12-02 17:3x) — 새 파일. 설계·사전 등록 docs/grpo_unified_20261202.md.
#   DS=navsim|b2d  GPU=<번호>(1 금지)  [SEEDS="0 1 2"]  [NEED_MIB=…]  [CAP_MIB=115000]
#   순서: CPU 시험 → (GPU 메모리 여유 대기) σ_ref 측정(G2-5 규칙, 변형 U, 10 step + 예열 5) → 시드별 3000 step 학습(시그널 종료만 재시도).
#   평가는 하지 않는다(사전 등록 §5: NAVSIM 새 held 관문 → navtest·navhard 1 회, B2D val 1 회 — 별도 단계).
#   정지: results/grpo_unified_20261202/<DS>/STOP 파일을 만들면 다음 GPU 작업 전에 멈춘다(진행 중 학습은 latest.pth 250 step 단위로 남음).
#   GPU 메모리 대기: 사용 중 + NEED_MIB ≤ CAP_MIB(80 % 규칙 ≈ 115 GB)일 때만 띄운다. 다른 작업을 멈추거나 건드리지 않는다.
#   사용(사본으로 실행 — 실행 중 스크립트 편집 금지 규칙):
#     cp scripts/grpo_unified/run_grpo_unified_20261202.sh results/grpo_unified_20261202/run_<DS>.<시각>.sh
#     DS=b2d GPU=2 setsid nohup bash results/grpo_unified_20261202/run_b2d.<시각>.sh > results/grpo_unified_20261202/chain_b2d.log 2>&1 < /dev/null &
source /home1/irteam/data-vol1/hipad_env.sh || { echo "hipad_env.sh source 실패"; exit 1; }
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source scripts/common.sh
set -e
set -u
unset HIPAD_DAF_DETERMINISTIC
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=8
export OPENBLAS_CORETYPE=SkylakeX      # common_b2d 주석: 이 서버 OpenBLAS 행렬곱 결함 회피
export PYTHONPATH=.
DS=${DS:?DS=navsim|b2d}
GPU=${GPU:?GPU 번호}
SEEDS=${SEEDS:-"0 1 2"}
CAP_MIB=${CAP_MIB:-115000}
MAX_RETRY=${MAX_RETRY:-2}
[ "$GPU" != 1 ] || die "GPU1 사용 금지"
export CUDA_VISIBLE_DEVICES=$GPU UNIFIED_GRPO_GPU=$GPU
case "$DS" in
  navsim)
    MCFG=configs/navsim/v2_teacher/stage2/mcmc_sft_vz0_b32/sft_mcmc.py
    INIT=results/hipad_navsim_laq_v2_teacher_stage3_gtfilt_vz0_b32_sft_mcmc_s0/iter_25812_ema.pth
    OLDG=results/grpo_navsim_vz0_b32_20261112/gates
    TL=tools/grpo_unified/train_loop_navsim.py
    NEED_MIB=${NEED_MIB:-14000} ;;
  b2d)
    MCFG=configs/b2d/v2_teacher/stage2/mcmc_sft/sft_mcmc.py
    INIT=results/hipad_b2d_laq_v2_teacher_stage3_sft_mcmc_s0/iter_35212_ema.pth
    OLDG=results/b2d_grpo_20261112/gates
    TL=tools/grpo_unified/train_loop_b2d.py
    NEED_MIB=${NEED_MIB:-30000} ;;
  *) die "DS=$DS" ;;
esac
RD=results/grpo_unified_20261202/$DS
GATES=$RD/gates
mkdir -p "$RD" "$GATES"
exec 7>"$RD/.chain.lock"; flock -n 7 || die "$DS 체인이 이미 실행 중($RD/.chain.lock)"
log "=== 통일 GRPO 체인 DS=$DS GPU$GPU SEEDS=\"$SEEDS\" INIT=$INIT ==="
for f in "$MCFG" "$INIT" "$TL" "$OLDG/b0_stats.json" "$OLDG/mu_ref.npz" configs/grpo_unified/${DS}_s0.py; do [ -e "$f" ] || die "없음: $f"; done
stop_check() { [ ! -e "$RD/STOP" ] || die "STOP 파일($RD/STOP) — 정지"; }

if [ ! -f "$RD/.cputest_ok" ]; then
    CUDA_VISIBLE_DEVICES="" $PY tools/grpo_unified/tests/test_unified_cpu.py > "$RD/cputest.log" 2>&1 || die "CPU 시험 실패($RD/cputest.log)"
    touch "$RD/.cputest_ok"
fi
CUDA_VISIBLE_DEVICES="" $PY tools/navsim/grpo/check_load.py --config "$MCFG" --ckpt "$INIT" > /dev/null || die "엄격 적재 실패: $MCFG ← $INIT"

gpu_room() {
    local used
    used=$(nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader,nounits) || die "nvidia-smi 실패"
    [ $((used + NEED_MIB)) -le "$CAP_MIB" ] && return 0
    log "  GPU$GPU 사용 ${used} MiB + 필요 ${NEED_MIB} > 상한 ${CAP_MIB} — 10분 뒤 재확인"; return 1
}
launch_gate() {   # 두 체인이 같은 GPU 를 동시에 재지 않도록 전역 잠금 아래에서 확인하고, 띄운 뒤 메모리가 잡힐 때까지 3분 잡고 있는다
    while : ; do
        stop_check
        exec 6>"results/grpo_unified_20261202/.gpu${GPU}_launch.lock"
        flock 6
        if gpu_room; then return 0; fi
        exec 6>&-
        sleep 600
    done
}
run_job() {   # $1 로그 접두, 나머지 명령 — 시그널 종료(rc ≥ 128)만 재시도(train_loop 가 latest.pth 에서 재개)
    local pre=$1; shift
    local try=0 rc lg TP
    while : ; do
        launch_gate
        lg="${pre}_try${try}_$(date +%m%d_%H%M%S).log"
        log "기동 GPU$GPU try $try → $lg"
        rc=0
        setsid "$@" > "$lg" 2>&1 < /dev/null 6>&- 7>&- &
        TP=$!
        sleep 180; exec 6>&-   # 메모리가 잡힐 시간(3분) 뒤 기동 잠금 해제
        wait $TP || rc=$?
        kill -TERM -- -$TP 2>/dev/null || true; sleep 5; kill -KILL -- -$TP 2>/dev/null || true
        [ "$rc" = 0 ] && return 0
        [ "$rc" = 3 ] && return 3
        [ "$rc" -ge 128 ] || die "실패 rc=$rc — 결정적 실패로 보고 정지($lg)"
        try=$((try + 1)); [ $try -gt "$MAX_RETRY" ] && die "재시도 초과($lg)"
        log "시그널 종료 rc=$rc → 60초 뒤 재개"; sleep 60
    done
}

# σ_ref (G2-5 규칙: γ 중앙값 ∈ [0.5, 2] 면 0.15 유지, 아니면 σ_ref² × 2^round(log2(1/γ)))
if [ ! -f "$GATES/sigma_ref.json" ]; then
    run_job "$GATES/sigma" $PY $TL configs/grpo_unified/${DS}_s0.py --model-config "$MCFG" --init-ckpt "$INIT" \
        --work-dir "$GATES/sigma_wd" --measure-sigma-ref 10 --no-b0 --no-mu-ref --no-resume || die "σ_ref 측정 실패"
    cp "$GATES/sigma_wd/sigma_ref.json" "$GATES/sigma_ref.json.tmp" && mv "$GATES/sigma_ref.json.tmp" "$GATES/sigma_ref.json"
fi
SREF=$($PY -c "import json;print(json.load(open('$GATES/sigma_ref.json'))['sigma_ref'])")
log "σ_ref = $SREF ($GATES/sigma_ref.json)"
for s in $SEEDS; do
    wd=$RD/runs/s$s
    mkdir -p "$wd"
    if [ -f "$wd/DONE" ] || [ -f "$wd/G3_STOP.json" ]; then log "s$s 이미 끝"; continue; fi
    rc=0
    run_job "$wd/train" $PY $TL configs/grpo_unified/${DS}_s$s.py --model-config "$MCFG" --init-ckpt "$INIT" --work-dir "$wd" \
        --sigma-ref "$SREF" --b0-stats "$OLDG/b0_stats.json" --mu-ref "$OLDG/mu_ref.npz" || rc=$?
    [ "$rc" = 3 ] && log "s$s: G3 중단(기록, 중단 시점 EMA 보존)"
    [ -f "$wd/final_ema.pth" ] || die "$wd/final_ema.pth 없음(rc=$rc)"
    log "s$s 학습 끝: $wd/final_ema.pth"
done
log "=== 완료 DS=$DS: $(for s in $SEEDS; do printf '%s ' $RD/runs/s$s/final_ema.pth; done) ==="
