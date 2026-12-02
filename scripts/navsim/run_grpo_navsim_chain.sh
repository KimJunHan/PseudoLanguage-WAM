#!/bin/bash
# 수정(2026-11-09): C3 GRPO(NAVSIM) 체인 — 신규 파일, 미기동(기동은 사용자 승인 사항, 독립 검토 2회 뒤).
#   설계 docs/c3_grpo_design.md(v4.1 + 11-09 개정), 구현 기록 docs/c3_grpo_impl_log.md §8.
#   전제: docs/grpo_model_flag_20261109.diff 적용(모델 플래그). 미적용이면 첫 GPU 단계에서 즉시 실패한다.
#   필수 환경변수(기본값 없음 — 1·2단계 이름이 ..._ddp2_gtfilt 계열로 바뀌므로 하드코딩하지 않는다):
#     GRPO_INIT_CKPT  시작 체크포인트(사용자 결정 11-06: NAVSIM MCMC SFT 시드 0 EMA)
#     MODEL_CFG       그 체크포인트의 모델 config(학습 config, 예: 2단계 train_e3_nuim 계열 — 덤프·학습 공통)
#     TEST_CFG        navtest 추론 config(MODE=eval)
#     GRPO_TAG        산출 폴더 이름(예: mcmc_s0_gtfilt) → results/grpo_navsim/$GRPO_TAG/{gates,runs}, evaluation/grpo_navsim_$GRPO_TAG/
#   선택: GRPO_GPU(기본 3; 2 금지; 0 은 HIPAD_ALLOW_GPU0=1 이고 MODE=gates 일 때만), RUNS(MODE=runs/eval 대상, 기본 = §13 축소 순서),
#         ALT_CKPT(내부 보류 비교 대상, 예: 2단계 EMA — §1 대체 규칙(제안)), CHAIN_DRYRUN=1(정적 검사·대기 조건 1회만, GPU 사용 없음),
#         MAX_RETRY(기본 2: 시그널 종료 rc ≥ 128 만 재시도 — 학습은 latest.pth 에서 재개).
#   MODE
#     gates : ① G1 1k 덤프(hash_first:1000) → ② G1(κ, no-go 면 정지) → ③ G0(학생 커널, sensitivity.py --dump) →
#             ④ navtrain 전체 덤프(μ_ref·B0) → ⑤ B0 argmax 채점 → ⑥ G2-6 → ⑦ G2-1·2·3 → ⑧ G2-7 메모리(격리 켬/끔) → ⑨ G2-5 σ_ref
#             (B1 규칙, Full 기록) → [ALT_CKPT 있으면] 내부 보류(hash_mod:20:0) 덤프·채점 두 체크포인트.
#     runs  : RUNS 순서대로 train_loop.py(관문 산출물 gates/). 종료 코드 3 = G3 중단(기록하고 다음 런). 그 밖 실패 = 정지.
#     eval  : 런마다 final_ema.pth → navtest 추론(TEST_CFG, tools/test.py) → EPDMS(run_navsim_eval_cpu8.sh) → navhard two-stage(평가 전용).
#             시작 체크포인트(B0)도 같은 경로로 평가.
#     stats : bootstrap_stats.py(navtest 로그 블록 10k, IUT + Holm) → evaluation/grpo_navsim_$GRPO_TAG/stats.json
#   병렬(검토 B, 11-09): GPU3 와 GPU1(GRPO_ALLOW_GPU=1 필요, 사용자 승인 사항) 두 체인을 같은 GRPO_TAG 로 띄울 수 있다.
#     MODE=runs·eval 은 시작 시 tools/navsim/grpo/chain_guard.py claim 으로 RUNS 를 등록하고, 살아 있는 다른 체인의 RUNS 와 겹치면 die.
#     train_loop 는 work_dir/.train.lock, 평가는 출력 폴더 .eval.lock 을 비차단 flock 으로 잡는다. MODE=gates 는 태그 당 하나
#     ($ROOTD/.gates.lock). MODE=stats 는 GPU 를 쓰지 않고 RUNS 와 무관하게 전체 12 런으로 한 번($ROOTD/.stats.lock).
#   관문 강제(검토 B): MODE=gates 끝과 MODE=runs 시작에 chain_guard.py gates 로 pass 플래그·G2-7 메모리를 확인하고 실패면 die.
#     G2-2·G2-3c 의 바뀐 기준은 results/.grpo_gate_criteria_approved(사용자 결정 기록) 파일이 있을 때만 쓴다.
#   안전 규칙(MCMC 체인과 같다): 실패 = 정지(die), 이 체인 표식이 없는 기존 폴더는 덮어쓰지 않음, GPU 프로세스 정리는 setsid 프로세스 그룹으로만,
#     GPU 별 잠금 results/.grpo_navsim_gpu<N>.lock. 다른 체인의 잠금 파일은 열지 않는다.
#   사용: GRPO_INIT_CKPT=... MODEL_CFG=... TEST_CFG=... GRPO_TAG=... MODE=gates \
#           setsid nohup bash scripts/navsim/run_grpo_navsim_chain.sh > results/grpo_navsim_<tag>_gates.log 2>&1 < /dev/null &
CHAIN_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)   # hipad_env.sh 가 cwd 를 바꿀 수 있어 먼저 구한다
source /home1/irteam/data-vol1/hipad_env.sh || { echo "hipad_env.sh source 실패"; exit 1; }
cd "$CHAIN_ROOT"
source scripts/common.sh
set -e
set -u
MODE=${MODE:-gates}
DRY=${CHAIN_DRYRUN:-0}
GPU=${GRPO_GPU:-3}
MAX_RETRY=${MAX_RETRY:-2}
INIT=${GRPO_INIT_CKPT:?GRPO_INIT_CKPT 필요(시작 체크포인트, 하드코딩 금지)}
MCFG=${MODEL_CFG:?MODEL_CFG 필요}
TAG=${GRPO_TAG:?GRPO_TAG 필요}
TCFG=${TEST_CFG:-}
ALT=${ALT_CKPT:-}
ALL_RUNS="full_s0 b1_s0 c1_s0 full_s1 b1_s1 aa_s0 ad_s0 b2_s0 ab_s0 r_s0 p_s0 c2_s0"
RUNS=${RUNS:-$ALL_RUNS}
APPROVED=results/.grpo_gate_criteria_approved
GC=configs/navsim/v2_teacher/grpo
ROOTD=results/grpo_navsim/$TAG
GATES=$ROOTD/gates
EVD=evaluation/grpo_navsim_$TAG
NAVSIM_ENV_SH=scripts/navsim/navsim_env.sh
INFOS=data/infos/navsim_20261019/navsim_navtest.pkl
OWN_MARK=.chain_grpo_navsim
G=tools/navsim/grpo
case "$GPU" in
    2) die "GPU2 는 Bench2Drive 전용 — 사용 금지" ;;
    0) [ "${HIPAD_ALLOW_GPU0:-0}" = 1 ] && [ "$MODE" = gates ] || die "GPU0 은 HIPAD_ALLOW_GPU0=1 + MODE=gates 전용" ;;
    3) ;;
    *) [ "${GRPO_ALLOW_GPU:-}" = "$GPU" ] || die "GPU$GPU — NAVSIM 은 GPU3 전용(다른 장치는 GRPO_ALLOW_GPU=$GPU 로 명시, 사용자 승인 사항)" ;;
esac
export CUDA_VISIBLE_DEVICES=$GPU
export OMP_NUM_THREADS=8
export PYTHONPATH=.
# 잠금 파일은 results/ 바로 아래(태그 폴더를 표식 없이 만들지 않는다 — claim_dir 이 표식과 함께 만든다. 검토 B 재검토 11-09)
if [ "$MODE" = stats ]; then
    exec 7>"results/.grpo_navsim_${TAG}_stats.lock"; flock -n 7 || die "$TAG 의 stats 가 이미 실행 중"
else
    exec 7>"results/.grpo_navsim_gpu${GPU}.lock"; flock -n 7 || die "GPU$GPU 의 GRPO 체인이 이미 실행 중"
fi
if [ "$MODE" = gates ]; then exec 6>"results/.grpo_navsim_${TAG}_gates.lock"; flock -n 6 || die "$TAG 의 MODE=gates 가 다른 체인에서 실행 중"; fi
check_gates() { $PY $G/chain_guard.py gates --gates-dir "$GATES" --approved "$APPROVED" --init "$INIT" || die "관문 실패 — $GATES/gates_check.json"; }
claim_runs() {  # $1 mode
    [ "$DRY" = 1 ] && return 0
    claim_dir "$ROOTD"
    $PY $G/chain_guard.py claim --dir "$ROOTD" --mode "$1" --gpu "$GPU" --runs "$RUNS" --pid $$ || die "RUNS 가 살아 있는 다른 체인과 겹친다(위 출력)"
}

claim_dir() {
    local d=$1
    if [ -e "$d" ] && [ ! -f "$d/$OWN_MARK" ]; then die "$d 가 이미 있고 이 체인이 만든 폴더가 아니다(표식 $OWN_MARK 없음) — 덮어쓰지 않음"; fi
    [ "$DRY" = 1 ] && return 0
    mkdir -p "$d"; [ -f "$d/$OWN_MARK" ] || echo "$(date) $0 pid $$ init=$INIT" > "$d/$OWN_MARK"
}
run_gpu_job() {  # $1 로그, 나머지 = 명령. setsid 프로세스 그룹으로 띄우고 끝나면 그 그룹만 정리. 반환 = rc
    local lg=$1; shift
    local TP rc=0
    setsid "$@" > "$lg" 2>&1 < /dev/null 6>&- 7>&- 8>&- &
    TP=$!; wait $TP || rc=$?
    kill -TERM -- -$TP 2>/dev/null || true; sleep 10; kill -KILL -- -$TP 2>/dev/null || true
    return $rc
}
with_retry() {  # $1 이름, $2 로그 접두, 나머지 명령. 시그널 종료(rc ≥ 128)만 재시도
    local name=$1 pre=$2; shift 2
    local try=0 rc lg
    while : ; do
        lg="${pre}_try${try}_$(date +%m%d_%H%M%S).log"
        log "$name (GPU$GPU, try $try) → $lg"
        rc=0; run_gpu_job "$lg" "$@" || rc=$?
        [ "$rc" = 0 ] && return 0
        [ "$rc" = 3 ] && return 3
        [ "$rc" -ge 128 ] || die "$name 실패 rc=$rc — 결정적 실패로 보고 정지($lg)"
        try=$((try + 1)); [ $try -gt "$MAX_RETRY" ] && die "$name 재시도 초과($lg)"
        log "$name 시그널 종료 rc=$rc → 60초 뒤 재개"; sleep 60
    done
}
navsim() { ( source $NAVSIM_ENV_SH && export PYTHONPATH=. && "$NAVSIM_PY" "$@" ); }
ckpt_ready() {
    [ -f "$1" ] || { log "  체크포인트 없음: $1"; return 1; }
    CUDA_VISIBLE_DEVICES="" $PY - "$1" <<'PYEOF' || { log "  $1 를 열 수 없다(쓰는 중이거나 손상)"; return 1; }
import sys, torch
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
sd = ck.get("state_dict", ck)
assert len(sd) > 100, len(sd)
PYEOF
}
wait_until() {
    local name=$1 iv=$2; shift 2
    while : ; do
        if "$@"; then log "[대기 통과] $name"; return 0; fi
        if [ "$DRY" = 1 ]; then log "[DRYRUN] $name: 아직 준비 안 됨"; return 0; fi
        log "$name 대기 → ${iv}초 뒤 다시 확인"; sleep "$iv"
    done
}
gpu_idle() {
    local a
    a=$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader) || die "nvidia-smi 실패(GPU$GPU)"
    [ -z "$a" ] && return 0
    log "  GPU$GPU 사용 중(PID $(echo $a | tr '\n' ' '))"; return 1
}
wait_gpu() { [ "$GPU" = 0 ] && return 0; wait_until "GPU$GPU 비어 있음" 600 gpu_idle; }   # GPU0 은 공용(비우기 대기 없음, 20 GB 상한)
GPU_CAP=""; [ "$GPU" = 0 ] && GPU_CAP="--max-gpu-mib 20000"

# ---------------------------------------------------------------- 0) 정적 검사
log "=== GRPO NAVSIM 체인 MODE=$MODE GPU$GPU TAG=$TAG INIT=$INIT DRYRUN=$DRY ==="
[ -f "$MCFG" ] || die "MODEL_CFG 없음: $MCFG"
for r in $RUNS; do [ -f "$GC/$r.py" ] || die "런 config 없음: $GC/$r.py"; done
grep -q "infer_noise_broadcast" models/decoder/noise_t/plan_diffusion_map.py && grep -q "plan_grad_isolation" models/decoder/unified_decoder.py \
    || die "모델 플래그 미적용 — docs/grpo_model_flag_20261109.diff 를 먼저 적용(검토 2회 뒤)"
( source $NAVSIM_ENV_SH
  [ -x "${NAVSIM_PY:-}" ] && ls "$NAVSIM_EXP_ROOT/metric_cache_navtrain"/metadata/*.csv >/dev/null 2>&1 ) || die "NAVSIM 채점 환경 확인 실패"
[ -f data/navsim/grpo/pdm_centerlines_navtrain/index.json ] || die "PDM 중심선 없음"
wait_until "시작 체크포인트 $INIT" 1800 ckpt_ready "$INIT"
[ -z "$ALT" ] || wait_until "비교 체크포인트 $ALT" 1800 ckpt_ready "$ALT"
# CPU 단위 시험(시험 18 은 GRPO_TEST_CKPT/CFG = 이 체인의 INIT/MODEL_CFG 로 엄격 적재·키 누락 검출)과 적재 검사(MODEL_CFG, eval 에선 TEST_CFG 로 한 번 더)
if [ "$DRY" = 1 ] && [ ! -f "$INIT" ]; then
    log "[DRYRUN] $INIT 아직 없음 — CPU 단위 시험·적재 검사는 체크포인트가 생긴 뒤 본 실행에서 한다"
else
    GRPO_TEST_CKPT="$INIT" GRPO_TEST_CFG="$MCFG" CUDA_VISIBLE_DEVICES="" $PY $G/tests/test_train_loop_cpu.py > "results/.grpo_navsim_${TAG}_cputest.log" 2>&1 \
        || die "CPU 단위 시험 실패(results/.grpo_navsim_${TAG}_cputest.log)"
    for ck in "$INIT" $ALT; do
        CUDA_VISIBLE_DEVICES="" $PY $G/check_load.py --config "$MCFG" --ckpt "$ck" > /dev/null || die "$ck 가 $MCFG 모델에 엄격 적재되지 않는다"
    done
fi
if [ "$DRY" = 1 ]; then log "=== DRYRUN 끝 ==="; exit 0; fi

# ---------------------------------------------------------------- 단계
dump() {  # $1 폴더 $2 장면 선택 $3 체크포인트
    claim_dir "$1"
    [ -f "$1/DONE" ] && { log "덤프 있음: $1"; return 0; }
    wait_gpu
    with_retry "덤프 $2" "$1/dump_gpu$GPU" $PY $G/dump_rollout.py --model-config "$MCFG" --ckpt "$3" --out "$1" --scene-select "$2" $GPU_CAP
    [ -f "$1/DONE" ] || die "$1/DONE 없음(덤프 미완료)"
}
gates() {
    claim_dir "$ROOTD"; claim_dir "$GATES"
    dump "$GATES/dump_g1" hash_first:1000 "$INIT"
    if [ ! -f "$GATES/g1.json" ]; then
        log "G1(CPU 16 워커)"
        navsim $G/gate_score.py g1 --dump "$GATES/dump_g1/dump.npz" --out "$GATES" --workers 16 > "$GATES/g1.log" 2>&1 || die "G1 실패"
    fi
    dec=$($PY -c "import json;print(json.load(open('$GATES/g1.json'))['decision'])")
    [ "$dec" = go ] || die "G1 no-go — 곡선 $GATES/g1.json 을 사용자에게 보고(방법 재검토)"
    kappa=$($PY -c "import json;print(json.load(open('$GATES/g1.json'))['kappa'])")
    if [ ! -f "$GATES/g0_kernel.json" ]; then
        log "G0(학생, κ=$kappa)"
        ( source $NAVSIM_ENV_SH && export PYTHONPATH=. && "$NAVSIM_PY" $G/sensitivity.py --metric-cache "$NAVSIM_EXP_ROOT/metric_cache_navtrain" \
            --dump "$GATES/dump_g1/sens.npz" --kappa "$kappa" --per-type 50 --max-tokens 1000 --workers 16 --label 학생 \
            --out "$GATES/g0" ) > "$GATES/g0.log" 2>&1 || die "G0 실패"
        cp "$GATES/g0/g0_kernel.json" "$GATES/g0_kernel.json"
    fi
    dump "$GATES/dump_full" all "$INIT"
    ln -sfn dump_full/mu_ref.npz "$GATES/mu_ref.npz"
    if [ ! -f "$GATES/b0_stats.json" ]; then
        log "B0 argmax 채점(CPU 16 워커)"
        navsim $G/gate_score.py b0 --dump "$GATES/dump_full/dump.npz" --out "$GATES" --workers 16 > "$GATES/b0.log" 2>&1 || die "B0 채점 실패"
    fi
    [ -f "$GATES/g2_6.json" ] || navsim $G/gate_score.py g2_6 --dump "$GATES/dump_g1/dump.npz" --out "$GATES" --workers 16 \
        > "$GATES/g2_6.log" 2>&1 || die "G2-6 실패"
    if [ ! -f "$GATES/g2_123.json" ]; then
        wait_gpu
        with_retry "G2-1·2·3" "$GATES/g2_123" $PY $G/g2_tests.py --model-config "$MCFG" --ckpt "$INIT" --out "$GATES/g2_123.json" --deterministic-daf $GPU_CAP
    fi
    G27="$PY $G/train_loop.py $GC/full_s0.py --model-config $MCFG --init-ckpt $INIT --gates-dir $GATES --sigma-ref 0.15 --no-b0 --smoke --max-steps 3 --hold-all-graphs --no-resume $GPU_CAP"
    if [ ! -f "$GATES/g2_7_on/mem_summary.json" ]; then
        claim_dir "$GATES/g2_7_on"; wait_gpu
        with_retry "G2-7 격리 켬" "$GATES/g2_7_on/run" $G27 --work-dir "$GATES/g2_7_on"
    fi
    if [ ! -f "$GATES/g2_7_off/rc" ]; then   # 격리 끔은 비교 기록만(메모리 부족 종료도 결과) — 실패해도 정지하지 않는다
        claim_dir "$GATES/g2_7_off"; wait_gpu
        rc=0; run_gpu_job "$GATES/g2_7_off/run_gpu$GPU.log" $G27 --work-dir "$GATES/g2_7_off" --no-isolation || rc=$?
        echo "$rc" > "$GATES/g2_7_off/rc"; log "G2-7 격리 끔 rc=$rc(기록)"
    fi
    for v in b1 full; do
        [ -f "$GATES/g2_5_$v/sigma_ref_$( [ $v = b1 ] && echo B1 || echo Full ).json" ] && continue
        claim_dir "$GATES/g2_5_$v"
        wait_gpu
        with_retry "G2-5 σ_ref($v)" "$GATES/g2_5_$v/run" $PY $G/train_loop.py $GC/${v}_s0.py --model-config "$MCFG" --init-ckpt "$INIT" \
            --work-dir "$GATES/g2_5_$v" --gates-dir "$GATES" --no-b0 --measure-sigma-ref 10 --no-resume $GPU_CAP
    done
    cp "$GATES/g2_5_b1/sigma_ref.json" "$GATES/sigma_ref.json"
    if [ -n "$ALT" ]; then   # §1 대체 규칙(제안): navtrain 내부 보류 집합 점수로만 비교
        dump "$GATES/holdout_init" hash_mod:20:0 "$INIT"
        dump "$GATES/holdout_alt" hash_mod:20:0 "$ALT"
        for h in init alt; do
            [ -f "$GATES/b0_stats_holdout_$h.json" ] || navsim $G/gate_score.py b0 --dump "$GATES/holdout_$h/dump.npz" --out "$GATES" \
                --tag "_holdout_$h" --workers 16 > "$GATES/holdout_$h.log" 2>&1 || die "보류 채점 실패($h)"
        done
        log "내부 보류: $(grep -h epdms_mean $GATES/b0_stats_holdout_*.json | tr -s ' ')"
    fi
    check_gates
    log "=== 관문 완료: κ=$kappa, σ_ref=$($PY -c "import json;print(json.load(open('$GATES/sigma_ref.json'))['sigma_ref'])") ==="
}
runs() {
    for f in g1.json sigma_ref.json g0_kernel.json b0_stats.json mu_ref.npz; do [ -e "$GATES/$f" ] || die "관문 산출물 없음: $GATES/$f(MODE=gates 먼저)"; done
    check_gates
    claim_runs runs
    claim_dir "$ROOTD/runs"
    for r in $RUNS; do
        wd=$ROOTD/runs/$r
        claim_dir "$wd"
        if [ -f "$wd/DONE" ] || [ -f "$wd/G3_STOP.json" ]; then log "$r 이미 끝남 — 넘어감"; continue; fi
        wait_gpu
        rc=0
        with_retry "학습 $r" "$wd/train_gpu$GPU" $PY $G/train_loop.py $GC/$r.py --model-config "$MCFG" --init-ckpt "$INIT" --work-dir "$wd" \
            --gates-dir "$GATES" || rc=$?
        [ "$rc" = 3 ] && log "$r: G3 중단(기록, 다음 런)" || log "$r 완료"
    done
}
eval_one() {  # $1 체크포인트 $2 출력 [$3=busy_ok: 다른 체인이 평가 중이면 넘어감(공통 b0)]
    local ck=$1 out=$2 busy_ok=${3:-}
    claim_dir "$out"
    exec 8>"$out/.eval.lock"
    if ! flock -n 8; then
        [ -n "$busy_ok" ] && { log "$out 는 다른 체인이 평가 중 — 넘어감"; exec 8>&-; return 0; }
        die "$out 평가가 다른 체인에서 실행 중(.eval.lock)"
    fi
    if [ ! -f "$out/.load_ok" ]; then
        CUDA_VISIBLE_DEVICES="" $PY $G/check_load.py --config "$TCFG" --ckpt "$ck" > "$out/check_load.log" 2>&1 \
            || die "$ck 가 $TCFG 모델에 엄격 적재되지 않는다($out/check_load.log)"
        touch "$out/.load_ok"
    fi
    if [ ! -f "$out/.infer_done" ]; then
        wait_gpu
        run_eval "$TCFG" "$ck" "$out" || die "$out 추론 실패"
        [ -f "$out/navsim_pred.pkl" ] || die "$out/navsim_pred.pkl 없음"
        touch "$out/.infer_done"
    fi
    if [ ! -f "$out/.epdms_done" ]; then
        ( source $NAVSIM_ENV_SH && bash tools/navsim/run_navsim_eval_cpu8.sh "$out/navsim_pred.pkl" "$out/epdms" "$INFOS" ) || die "$out EPDMS 실패"
        touch "$out/.epdms_done"
    fi
    if [ ! -f "$out/.navhard_done" ]; then
        wait_gpu
        bash scripts/navsim/run_navhard_infer.sh "$TCFG" "$ck" "${out}_navhard" || die "${out}_navhard 실패"
        touch "$out/.navhard_done"
    fi
    exec 8>&-
}
evals() {
    [ -n "$TCFG" ] && [ -f "$TCFG" ] || die "TEST_CFG 필요"
    claim_runs eval
    claim_dir "$EVD"
    eval_one "$INIT" "$EVD/b0" busy_ok
    for r in $RUNS; do
        ck=$ROOTD/runs/$r/final_ema.pth
        [ -f "$ck" ] || die "$ck 없음(런 미완료)"
        eval_one "$ck" "$EVD/$r"
    done
}
stats() {
    declare -A NM=([full]=Full [b1]=B1 [b2]=B2 [r]=R [p]=P [aa]=A-a [ab]=A-b [ad]=A-d [c1]=C1 [c2]=C2)
    declare -A SP=()
    stopped=""
    [ "$RUNS" = "$ALL_RUNS" ] || log "stats 는 RUNS 와 무관하게 전체 12 런으로 한 번 계산한다(지정 RUNS 무시)"
    for r in $ALL_RUNS; do
        b=${r%_s*}; csv=$(ls -t $EVD/$r/epdms/*.csv 2>/dev/null | head -1); [ -n "$csv" ] || die "$r CSV 없음"
        SP[${NM[$b]}]="${SP[${NM[$b]}]:+${SP[${NM[$b]}]},}$csv"
        [ -f "$ROOTD/runs/$r/G3_STOP.json" ] && stopped="$stopped ${NM[$b]}"
    done
    args=(); for k in "${!SP[@]}"; do args+=("$k=${SP[$k]}"); done
    $PY $G/bootstrap_stats.py --runs "${args[@]}" --infos "$INFOS" --out "$EVD/stats.json" --g3-stopped $stopped | tee "$EVD/stats.log"
}
case "$MODE" in
    gates) gates ;;
    runs) runs ;;
    eval) evals ;;
    stats) stats ;;
    *) die "MODE=$MODE — gates|runs|eval|stats" ;;
esac
log "=== MODE=$MODE 완료 ==="
