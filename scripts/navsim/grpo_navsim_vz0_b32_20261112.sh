#!/bin/bash
# 수정(2026-11-12): 새 체인(기동하지 않음; 기동은 사용자 승인 사항) — scripts/navsim/run_grpo_navsim_chain.sh(무수정)의 복사본을
#   vz0_b32 2단계 → MCMC SFT(scripts/navsim/mcmc_sft_navsim_vz0_b32{,_g3}_20261112.sh) 출력에 맞춘 것. 설계 docs/c3_grpo_design.md(v4.2),
#   구현 기록 docs/c3_grpo_impl_log.md §8, 바뀐 것 전체 docs/grpo_navsim_vz0_b32_20261112.diff.
#   파일 이름은 run_mcmc_sft_ 로 시작하지 않는다(다른 체인의 pgrep 대기에 걸리지 않게). results/.mcmc_sft_chain.lock 은 열지 않는다.
#   원본에서 바뀐 것:
#   (a) 경로 고정(환경 변수로 받지 않음 — 옛 산출물과 섞이지 않게): 태그 vz0_b32_20261112 →
#       results/grpo_navsim_vz0_b32_20261112/{select,gates,runs}, evaluation/grpo_navsim_vz0_b32_20261112/<런>, 표식 .chain_grpo_navsim_vz0_b32_20261112,
#       잠금 results/.grpo_navsim_vz0_b32_20261112_{gpu<N>,gates,stats}.lock, 승인 파일 results/.grpo_gate_criteria_approved_vz0_b32_20261112.
#       MODEL_CFG = stage2/mcmc_sft_vz0_b32/sft_mcmc.py(vz0 모델 + MCMC 정답 파일·plan_sft_key — BC 목표 "sft" 에 필요),
#       TEST_CFG = stage2/test_e3_nuim_gtfilt_vz0_b32.py, GRPO config = configs/navsim/v2_teacher/grpo_vz0_b32/(bc_target "sft" 만 다름).
#   (b) BC 목표 = MCMC SFT 정답(사용자 결정 11-09 19:04 U8). 정답 파일 results/mcmc_sft_navsim/s2e3nuim_gtfilt_vz0_b32_ema_v1/targets_mcmc.npz.
#   (c) 시작 체크포인트 선택 단계(select, 신규): 후보 = MCMC SFT 시드 0 EMA(사용자 결정 11-06 U7) 와 2단계 EMA.
#       설계 §1 대체 규칙 + 결정 N-C5(11-09 18:28 "채택 판정은 navtrain 내부 보류 점수로만"): navtrain 장면 해시 % 20 == 0 보류 집합을
#       GRPO 롤아웃 경로로 덤프(결정적 DAF 순전파 — 두 후보 비교를 재현 가능하게; 학습 아님)하고 ξ=0 argmax EPDMS 평균을 비교한다.
#       MCMC 평균 < 2단계 평균 일 때만 2단계 EMA, 그 밖은 MCMC SFT 시드 0. 결과 select/selection.json 은 한 번 쓰면 바꾸지 않는다.
#       navtest·navhard 는 쓰지 않는다. SELECT_RULE=fixed 면 보류 비교 없이 MCMC SFT 시드 0(U7 그대로).
#       원본의 ALT_CKPT(관문 끝의 기록용 보류 비교)는 이 단계로 옮겼다(관문 전에 판정해야 INIT 이 정해진다).
#   (d) 기다림: MCMC SFT 시드 0 EMA(results/<..>_sft_mcmc_s0/iter_25812_ema.pth) 있음 + MCMC 체인 표식 + 60초 크기 불변 + CPU 로 열림(meta.ema 원천)
#       + evaluation/<..>_sft_mcmc_s0_ema/.infer_done·.epdms_done(그 군의 MCMC 체인 단계 끝) + 정답 생성 .gen_done·targets_mcmc.npz.
#       GPU 는 nvidia-smi 로 비어 있고, 이 GPU 에 배정된 MCMC 체인(bash …mcmc_sft_navsim_vz0_b32(_g3)_20261112.sh, 환경 GPU=, 없으면 3)이
#       살아 있지 않을 때만 쓴다 — MCMC 체인의 군 사이 빈틈(EPDMS 채점 중)에 끼어들지 않게.
#   (e) GPU1·GPU3 병행(사용자 결정 11-09 "12 런 GPU1+3 병행·핵심 4개 먼저"): GRPO_GPU=1 또는 3(0·2 금지). GPU1 이면 GRPO_ALLOW_GPU=1 을 자동 설정.
#       MODE=all(기본) 은 두 GPU 에 같은 스크립트를 띄워도 된다: 관문 잠금을 먼저 잡은 체인이 select+gates 를 하고 다른 체인은 관문 완료를
#       기다린다(그 체인이 죽으면 잠금을 이어받아 남은 단계부터). 런은 고정 분배(chain_guard claim) 대신 **런별 잠금**으로 순서대로 집어 간다
#       (runs/.<런>.pick.lock — 먼저 빈 GPU 가 다음 런을 가져감). train_loop 의 work_dir/.train.lock 은 그대로.
#       기본 순서 = 핵심 4개 먼저: full_s0 b1_s0 full_s1 b1_s1 c1_s0 aa_s0 ad_s0 b2_s0 ab_s0 r_s0 p_s0 c2_s0 (원본 기본 = 설계 §13 축소 순서).
#   (f) 결정적 평가(사용자 결정 11-11·11-12): navtest 추론(tools/test.py)마다 그 명령에만 HIPAD_DAF_DETERMINISTIC=1 + --cfg-options cudnn_benchmark=False.
#       navhard 는 scripts/navsim/run_navhard_infer_det_20261112.sh(같은 두 가지를 더한 복사본). 학습·덤프·관문에는 넣지 않는다(시작 시 unset;
#       예외는 (c) 의 보류 비교 덤프 — 추론 전용).
#   (g) 원본 결함 수정: eval_one 이 "$out/.eval.lock" 을 fd 8 로 잡은 채 run_eval(같은 파일을 fd 9 로 flock -n)을 불러 항상 "이미 실행 중" 으로
#       die 했다(같은 프로세스라도 다른 open 은 flock 충돌 — 실측). 체인 쪽 잠금 이름을 .grpo_eval.lock 으로 바꿨다.
#   (h) 평가 순서: MODE=all 은 런마다 학습 → navtest 추론·EPDMS, 모든 런 뒤 시작 체크포인트(B0) navtest, 그다음 navhard(평가 전용) 를 런마다,
#       마지막에 12 런 navtest EPDMS 가 모두 있으면 stats(한 체인만, 잠금). 보고 수치 = GRPO 런 navtest EPDMS(최종 단계 값만).
#   (i) 정적 검사 추가: GRPO config 13개 Config.fromfile·bc_target "sft", MODEL_CFG 정답 경로·plan_sft_key, MODEL_CFG·TEST_CFG vz0 구조,
#       결정적 확장 import, 2단계 EMA 를 MODEL_CFG·TEST_CFG 에 CPU 엄격 적재(INIT 확정 전에도 구조 확인), CPU 단위 시험(GRPO_TEST_CKPT = 2단계 EMA).
#       INIT 확정 뒤 같은 검사를 INIT 로 한 번 더.
#       CPU 시험은 tools/navsim/grpo/tests/run_cpu_tests_vz0_b32_20261112.py(원 시험 22 개 그대로, 시험 21 의 git apply 단언만 현재 소스 기준 검사로 —
#       11-09 플래그 diff 는 적용됐으나 이후 같은 파일 수정으로 문맥이 달라져 정·역방향 모두 적용 불가가 됐다, 실측 11-12).
#   (j) CHAIN_DRYRUN=1: 정적 검사·대기 조건 1회 확인만. 폴더·잠금 파일·로그 파일을 만들지 않는다(CPU 시험 출력은 화면으로).
#   (l) 채점 서버 스레드: train_loop.py 의 채점 서버 명령에 OMP/OPENBLAS/MKL_NUM_THREADS=1 명시(수정 2026-11-12, 원 체인의 OMP 8 export 로 서버가
#       기동 즉시 RuntimeError — GPU0 스모크 실측). 체인의 CPU 채점 도구 호출(navsim())도 스레드 1.
#   (k) 승인 파일: 선택이 끝나면(그리고 없으면) GRPO_WRITE_APPROVAL=1(기본) 일 때 결정 기록(11-09 19:34 G2-2·G2-3c 기준 변경, 1시간 무응답 → 권장안)
#       과 확정 INIT 을 적어 만든다. 0 이면 만들지 않는다 → chain_guard 가 엄격 기준으로 판정(현 모델로는 G2-2·G2-3c 에서 정지할 가능성 큼).
#   MODE: all(기본) | select | gates(select 포함) | runs(학습만) | eval(navtest+navhard) | stats
#   사용(기동은 사용자 승인 뒤):
#     GRPO_GPU=3 setsid nohup bash scripts/navsim/grpo_navsim_vz0_b32_20261112.sh > results/grpo_navsim_vz0_b32_20261112_gpu3.log 2>&1 < /dev/null &
#     GRPO_GPU=1 setsid nohup bash scripts/navsim/grpo_navsim_vz0_b32_20261112.sh > results/grpo_navsim_vz0_b32_20261112_gpu1.log 2>&1 < /dev/null &
#     건식: CHAIN_DRYRUN=1 GRPO_GPU=3 bash scripts/navsim/grpo_navsim_vz0_b32_20261112.sh
# ---- 이하 원본(run_grpo_navsim_chain.sh) 머리 주석 요지 ----
# 수정(2026-11-09): C3 GRPO(NAVSIM) 체인 — gates: G1 1k 덤프 → G1(κ) → G0(학생 커널) → navtrain 전체 덤프(μ_ref·B0) → B0 채점 → G2-6 →
#   G2-1·2·3 → G2-7 메모리(격리 켬/끔) → G2-5 σ_ref. runs: train_loop.py(종료 코드 3 = G3 중단, 기록하고 다음 런). eval: final_ema → navtest·navhard.
#   stats: bootstrap_stats.py. 안전 규칙: 실패 = 정지(die), 이 체인 표식이 없는 기존 폴더는 덮어쓰지 않음, GPU 프로세스 정리는 setsid 그룹으로만.
CHAIN_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
source /home1/irteam/data-vol1/hipad_env.sh || { echo "hipad_env.sh source 실패"; exit 1; }
cd "$CHAIN_ROOT"
source scripts/common.sh
set -e
set -u
unset HIPAD_DAF_DETERMINISTIC                      # (f) 학습·덤프·관문에는 결정적 스위치를 넣지 않는다
export CUDA_DEVICE_ORDER=PCI_BUS_ID
MODE=${MODE:-all}
DRY=${CHAIN_DRYRUN:-0}
GPU=${GRPO_GPU:-3}
MAX_RETRY=${MAX_RETRY:-2}
# 수정(2026-11-12): 검토 A — 대체 규칙(보류 비교로 시작점 교체)은 사용자 미승인(docs/c3_grpo_design.md:75 "제안") → 기본 fixed(U7, MCMC 시드 0).
#   fixed 면 보류 비교를 하지 않는다(보류 장면은 SFT·GRPO 학습에도 들어가 진짜 보류가 아니다). #이전 기본 holdout
SELECT_RULE=${SELECT_RULE:-fixed}                  # (c) holdout | fixed
SFT_SEED=0                                         # U7: MCMC SFT 시드 0
EVAL_NAVHARD=${EVAL_NAVHARD:-1}
GRPO_WRITE_APPROVAL=${GRPO_WRITE_APPROVAL:-1}      # (k)
TAG=vz0_b32_20261112
ALL_RUNS="full_s0 b1_s0 c1_s0 full_s1 b1_s1 aa_s0 ad_s0 b2_s0 ab_s0 r_s0 p_s0 c2_s0"   # stats·chain_guard 의 12 런
ORDER_DEFAULT="full_s0 b1_s0 full_s1 b1_s1 c1_s0 aa_s0 ad_s0 b2_s0 ab_s0 r_s0 p_s0 c2_s0"   # (e) 핵심 4개 먼저
RUNS=${RUNS:-$ORDER_DEFAULT}
C2=configs/navsim/v2_teacher/stage2
MCFG=$C2/mcmc_sft_vz0_b32/sft_mcmc.py
TCFG=$C2/test_e3_nuim_gtfilt_vz0_b32.py
GC=configs/navsim/v2_teacher/grpo_vz0_b32
S2=hipad_navsim_laq_v2_teacher_stage2_e3_nuim_gtfilt_vz0_b32
S2_EMA=results/$S2/iter_129060_ema.pth
STAGE3=hipad_navsim_laq_v2_teacher_stage3_gtfilt_vz0_b32
MAXIT=25812
MCMC_NAME=${STAGE3}_sft_mcmc_s$SFT_SEED
MCMC_EMA=results/$MCMC_NAME/iter_${MAXIT}_ema.pth
MCMC_EVAL=evaluation/${MCMC_NAME}_ema
MCMC_MARK=.chain_navsim_mcmc_sft_vz0_b32
MCMC_CHAIN_RE='^bash [^ ]*mcmc_sft_navsim_vz0_b32(_g3)?_20261112\.sh'
TARGET_DIR=results/mcmc_sft_navsim/s2e3nuim_gtfilt_vz0_b32_ema_v1
TARGETS=$TARGET_DIR/targets_mcmc.npz
APPROVED=results/.grpo_gate_criteria_approved_$TAG
ROOTD=results/grpo_navsim_$TAG
SEL=$ROOTD/select
GATES=$ROOTD/gates
EVD=evaluation/grpo_navsim_$TAG
NAVSIM_ENV_SH=scripts/navsim/navsim_env.sh
INFOS=data/infos/navsim_20261019/navsim_navtest.pkl
NAVHARD_SH=scripts/navsim/run_navhard_infer_det_20261112.sh
EVAL_EXTRA=(cudnn_benchmark=False)
OWN_MARK=.chain_grpo_navsim_$TAG
G=tools/navsim/grpo
case "$GPU" in
    1) export GRPO_ALLOW_GPU=1 ;;   # (e) 사용자 결정 11-09: GPU1+3 병행
    3) ;;
    *) die "GRPO_GPU=$GPU — 이 체인은 GPU1 또는 GPU3 만(GPU0 공용·GPU2 Bench2Drive 금지)" ;;
esac
export CUDA_VISIBLE_DEVICES=$GPU
export OMP_NUM_THREADS=8
export PYTHONPATH=.
for r in $RUNS; do case " $ALL_RUNS " in *" $r "*) ;; *) die "RUNS 의 '$r' — 사전 등록 12 런만" ;; esac; done
[ "$(printf '%s\n' $RUNS | sort | uniq -d)" = "" ] || die "RUNS 중복"
case "$MODE" in all|select|gates|runs|eval|stats) ;; *) die "MODE=$MODE — all|select|gates|runs|eval|stats" ;; esac
case "$SELECT_RULE" in holdout|fixed) ;; *) die "SELECT_RULE=$SELECT_RULE — holdout|fixed" ;; esac
if [ "$DRY" != 1 ]; then   # (j) 건식이면 잠금 파일도 만들지 않는다
    if [ "$MODE" = stats ]; then exec 7>"results/.grpo_navsim_${TAG}_stats.lock"; flock -n 7 || die "stats 가 이미 실행 중"
    else exec 7>"results/.grpo_navsim_${TAG}_gpu${GPU}.lock"; flock -n 7 || die "GPU$GPU 의 이 GRPO 체인이 이미 실행 중"; fi
    exec 6>"results/.grpo_navsim_${TAG}_gates.lock"   # 관문 잠금(잡는 것은 gates_phase 에서)
fi

claim_dir() {
    local d=$1
    if [ -e "$d" ] && [ ! -f "$d/$OWN_MARK" ]; then die "$d 가 이미 있고 이 체인이 만든 폴더가 아니다(표식 $OWN_MARK 없음) — 덮어쓰지 않음"; fi
    [ "$DRY" = 1 ] && return 0
    mkdir -p "$d"; [ -f "$d/$OWN_MARK" ] || echo "$(date) $0 pid $$ GPU$GPU" > "$d/$OWN_MARK"
}
run_gpu_job() {  # $1 로그, 나머지 = 명령. setsid 프로세스 그룹으로 띄우고 끝나면 그 그룹만 정리. 반환 = rc
    local lg=$1; shift
    local TP rc=0
    setsid "$@" > "$lg" 2>&1 < /dev/null 4>&- 5>&- 6>&- 7>&- 8>&- &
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
# 수정(2026-11-12): CPU 채점 도구(gate_score·sensitivity)는 OMP 스레드 1 을 기본으로 가정(setdefault)하는데 체인의 OMP_NUM_THREADS=8 을 물려받으면
#   워커 16 × 8 스레드로 과다 구독된다(CPU 포화 서버) → 이 호출에만 1 #이전 navsim() { ( source … && "$NAVSIM_PY" "$@" ); }
navsim() { ( source $NAVSIM_ENV_SH && export PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 && "$NAVSIM_PY" "$@" ); }
jget() { $PY -c "import json,sys;print(json.load(open(sys.argv[1]))[sys.argv[2]])" "$1" "$2"; }
wait_until() {
    local name=$1 iv=$2; shift 2
    while : ; do
        if "$@"; then log "[대기 통과] $name"; return 0; fi
        if [ "$DRY" = 1 ]; then log "[DRYRUN] $name: 아직 준비 안 됨(실제 실행이면 ${iv}초 간격으로 대기)"; return 0; fi
        log "$name 대기 → ${iv}초 뒤 다시 확인"; sleep "$iv"
    done
}
size_stable() {  # $1 파일 — 60초 간격 크기 불변(DRYRUN 이면 1회만)
    local a b
    a=$(stat -c %s "$1" 2>/dev/null) || return 1
    [ "$DRY" = 1 ] && return 0
    sleep 60; b=$(stat -c %s "$1" 2>/dev/null) || return 1
    [ "$a" = "$b" ] || { log "  $1 크기 변하는 중($a → $b)"; return 1; }
}
ck_opens() {  # $1 체크포인트, $2 기대 EMA 원천 접미(예: ema_iter_25812.pth)
    CUDA_VISIBLE_DEVICES="" $PY - "$1" "$2" <<'PYEOF' || { log "  $1 를 열 수 없다(쓰는 중·손상·EMA 원천 불일치)"; return 1; }
import sys, torch
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
sd = ck.get("state_dict", ck)
assert len(sd) > 100, len(sd)
ema = ck["meta"]["ema"]
assert ema["n_updates"] > 0 and ema["source"].endswith(sys.argv[2]), ema
PYEOF
}
strict_check() {  # $1 config, $2 ckpt — CPU 엄격 적재(빠진 키 0, 남는 키는 config 와 같은 비저장 버퍼만)
    CUDA_VISIBLE_DEVICES="" $PY $G/check_load.py --config "$1" --ckpt "$2" > /dev/null || die "엄격 적재 실패: $1 ← $2"
    log "  엄격 적재 통과: $1 ← $2"
}
mcmc_chain_on_gpu() {  # (d) 이 GPU 에 배정된 MCMC 체인이 살아 있으면 0
    local p g
    for p in $(pgrep -f "$MCMC_CHAIN_RE" || true); do
        g=$(tr '\0' '\n' < /proc/$p/environ 2>/dev/null | sed -n 's/^GPU=//p' | head -1); g=${g:-3}
        [ "$g" = "$GPU" ] && { log "  GPU$GPU 에 MCMC SFT 체인 실행 중(PID $p)"; return 0; }
    done
    return 1
}
gpu_free() {
    local a
    mcmc_chain_on_gpu && return 1
    a=$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader) || die "nvidia-smi 실패(GPU$GPU)"
    [ -z "$a" ] && return 0
    log "  GPU$GPU 사용 중(PID $(echo $a | tr '\n' ' '))"; return 1
}
wait_gpu() { wait_until "GPU$GPU 비어 있음(MCMC 체인 종료 포함)" 600 gpu_free; }
s2_ready() { [ -f "$S2_EMA" ] || { log "  2단계 EMA 없음: $S2_EMA"; return 1; }; ck_opens "$S2_EMA" ema_iter_129060.pth; }
sft_ready() {  # (d)
    [ -f "$TARGET_DIR/.gen_done" ] && [ -f "$TARGETS" ] || { log "  정답 생성 미완료: $TARGET_DIR/.gen_done / $TARGETS"; return 1; }
    [ -f "$MCMC_EMA" ] || { log "  MCMC SFT EMA 없음: $MCMC_EMA"; return 1; }
    [ -f "results/$MCMC_NAME/$MCMC_MARK" ] || { log "  results/$MCMC_NAME 에 MCMC 체인 표식 $MCMC_MARK 없음"; return 1; }
    [ -f "$MCMC_EVAL/.infer_done" ] && [ -f "$MCMC_EVAL/.epdms_done" ] || { log "  MCMC 체인의 이 군 단계 미완료: $MCMC_EVAL/.infer_done·.epdms_done"; return 1; }
    size_stable "$MCMC_EMA" || return 1
    ck_opens "$MCMC_EMA" "ema_iter_${MAXIT}.pth"
}
gates_complete() {
    [ -f "$SEL/selection.json" ] || return 1
    local f
    for f in g1.json sigma_ref.json g0_kernel.json b0_stats.json mu_ref.npz gates_check.json; do [ -e "$GATES/$f" ] || return 1; done
    [ "$($PY -c "import json;print(json.load(open('$GATES/gates_check.json'))['passed'])")" = True ]
}
INIT=""
load_init() {
    [ -f "$SEL/selection.json" ] || die "$SEL/selection.json 없음(MODE=select/gates 먼저)"
    INIT=$(jget "$SEL/selection.json" init)
    [ -f "$INIT" ] || die "선택된 INIT 없음: $INIT"
}
check_gates() { $PY $G/chain_guard.py gates --gates-dir "$GATES" --approved "$APPROVED" --init "$INIT" || die "관문 실패 — $GATES/gates_check.json"; }

# ---------------------------------------------------------------- 0) 정적 검사
log "=== GRPO NAVSIM 체인(vz0_b32, MCMC SFT 시드 $SFT_SEED 기반) MODE=$MODE GPU$GPU RUNS=\"$RUNS\" SELECT_RULE=$SELECT_RULE DRYRUN=$DRY ==="
for f in "$MCFG" "$TCFG" "$GC/grpo_base.py" $NAVHARD_SH; do [ -f "$f" ] || die "없음: $f"; done
for r in $ALL_RUNS; do [ -f "$GC/$r.py" ] || die "런 config 없음: $GC/$r.py"; done
CUDA_VISIBLE_DEVICES="" $PY - "$GC" "$MCFG" "$TCFG" "$TARGETS" $ALL_RUNS <<'PYEOF' || die "config 검사 실패(위 출력)"
import sys
from mmcv import Config
gc, mcfg, tcfg, targets, runs = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:]
VAR = {"full": "Full", "b1": "B1", "b2": "B2", "r": "R", "p": "P", "aa": "A-a", "ab": "A-b", "ad": "A-d", "c1": "C1", "c2": "C2"}
for r in runs:
    g = Config.fromfile(f"{gc}/{r}.py").grpo
    b, s = r.rsplit("_s", 1)
    assert g.bc_target == "sft" and g.variant == VAR[b] and g.seed == int(s), (r, g.bc_target, g.variant, g.seed)
    assert (g.steps, g.M, g.G, g.micro_batch, g.accum, g.lr, g.lambda_bc, g.lambda_cls) == (3000, 4, 8, 8, 6, 1e-5, 0.1, 0.5), r
m = Config.fromfile(mcfg, import_custom_modules=False)
t = Config.fromfile(tcfg, import_custom_modules=False)
assert m.data.train.plan_sft_target_file == targets, m.data.train.plan_sft_target_file
dh = m.model.head.onedecoder_head
assert dh.plan_sft_key == "gt_ego_plan_sft_2hz", dh.plan_sft_key
assert dh.get("plan_diffusion", None) is not None
assert dh.num_stream_groups == 6, dh.num_stream_groups
for c in (m, t):
    h = c.model.head.onedecoder_head
    assert (h.det_refine_layer.vz_mode, h.det_anchor_encoder.vel_dims) == ("zero", 2), "vz0 구조 아님"
print(f"config 검사 통과: GRPO {len(runs)} 런(bc_target sft), MODEL_CFG 정답·plan_sft_key, MODEL_CFG·TEST_CFG vz0 구조")
PYEOF
grep -q "infer_noise_broadcast" models/decoder/noise_t/plan_diffusion_map.py && grep -q "plan_grad_isolation" models/decoder/unified_decoder.py \
    || die "GRPO 모델 플래그 미적용(docs/grpo_model_flag_20261109.diff)"
HIPAD_DAF_DETERMINISTIC=1 CUDA_VISIBLE_DEVICES="" $PY - <<'PYEOF' > /dev/null 2>&1 || die "결정적 커널 스위치 확인 실패(mmdet3d_plugin/ops/daf_det)"
import os, sys
from mmdet3d_plugin.ops import deformable_aggregation as D
assert os.environ.get("HIPAD_DAF_DETERMINISTIC") == "1"
D._daf_det_forward()
assert any("daf_det" in m for m in sys.modules)
PYEOF
log "결정적 커널 import 확인 — 평가 추론 추가: HIPAD_DAF_DETERMINISTIC=1 --cfg-options ${EVAL_EXTRA[*]}"
( source $NAVSIM_ENV_SH
  [ -x "${NAVSIM_PY:-}" ] && ls "$NAVSIM_EXP_ROOT/metric_cache_navtrain"/metadata/*.csv >/dev/null 2>&1 \
      && ls "${NAVSIM_METRIC_CACHE:-/nonexistent}"/metadata/*.csv >/dev/null 2>&1 ) || die "NAVSIM 채점 환경 확인 실패"
[ -f data/navsim/grpo/pdm_centerlines_navtrain/index.json ] || die "PDM 중심선 없음"
[ -f "$INFOS" ] || die "navtest info 없음: $INFOS"
if [ "$EVAL_NAVHARD" = 1 ]; then
    for f in data/infos/navsim_navhard_20261105/{navsim_navhard_two_stage,teacher_map_navhard,navsim_ego_input_navhard}.pkl; do [ -f "$f" ] || die "navhard 준비물 없음: $f"; done
fi
for d in "$ROOTD" "$EVD"; do if [ -e "$d" ] && [ ! -f "$d/$OWN_MARK" ]; then die "$d 가 이미 있고 이 체인이 만든 폴더가 아니다"; fi; done
wait_until "2단계 EMA $S2_EMA" 1800 s2_ready
if [ -f "$S2_EMA" ]; then   # (i) INIT 확정 전에도 구조 확인 — 2단계 EMA(후보 중 하나)로
    strict_check "$MCFG" "$S2_EMA"; strict_check "$TCFG" "$S2_EMA"
    if [ ! -f "$ROOTD/.cputest_s2ema_ok" ]; then
        if [ "$DRY" = 1 ]; then
            GRPO_TEST_CKPT="$S2_EMA" GRPO_TEST_CFG="$MCFG" CUDA_VISIBLE_DEVICES="" $PY $G/tests/run_cpu_tests_vz0_b32_20261112.py 2>&1 | tail -n 3 \
                ; [ "${PIPESTATUS[0]}" = 0 ] || die "CPU 단위 시험 실패(2단계 EMA)"
        else
            claim_dir "$ROOTD"
            GRPO_TEST_CKPT="$S2_EMA" GRPO_TEST_CFG="$MCFG" CUDA_VISIBLE_DEVICES="" $PY $G/tests/run_cpu_tests_vz0_b32_20261112.py > "$ROOTD/cputest_s2ema.log" 2>&1 \
                || die "CPU 단위 시험 실패($ROOTD/cputest_s2ema.log)"
            touch "$ROOTD/.cputest_s2ema_ok"
        fi
        log "CPU 단위 시험 통과(GRPO_TEST_CKPT=2단계 EMA, GRPO_TEST_CFG=$MCFG)"
    fi
fi

# ---------------------------------------------------------------- 단계
dump() {  # $1 폴더 $2 장면 선택 $3 체크포인트 [$4=det: 결정적 DAF 순전파(보류 비교 전용)]
    claim_dir "$1"
    [ -f "$1/DONE" ] && { log "덤프 있음: $1"; return 0; }
    wait_gpu
    if [ "${4:-}" = det ]; then
        with_retry "덤프 $2(결정적 DAF)" "$1/dump_gpu$GPU" env HIPAD_DAF_DETERMINISTIC=1 $PY $G/dump_rollout.py --model-config "$MCFG" --ckpt "$3" --out "$1" --scene-select "$2"
    else
        with_retry "덤프 $2" "$1/dump_gpu$GPU" $PY $G/dump_rollout.py --model-config "$MCFG" --ckpt "$3" --out "$1" --scene-select "$2"
    fi
    [ -f "$1/DONE" ] || die "$1/DONE 없음(덤프 미완료)"
}
select_phase() {  # (c)
    claim_dir "$ROOTD"; claim_dir "$SEL"
    [ -f "$SEL/selection.json" ] && { log "시작 체크포인트 선택 있음: $(jget "$SEL/selection.json" init)"; return 0; }
    if [ "$SELECT_RULE" = holdout ]; then
        dump "$SEL/holdout_mcmc" hash_mod:20:0 "$MCMC_EMA" det
        dump "$SEL/holdout_s2" hash_mod:20:0 "$S2_EMA" det
        local h
        for h in mcmc s2; do
            [ -f "$SEL/b0_stats_holdout_$h.json" ] || navsim $G/gate_score.py b0 --dump "$SEL/holdout_$h/dump.npz" --out "$SEL" \
                --tag "_holdout_$h" --workers 16 > "$SEL/holdout_$h.log" 2>&1 || die "보류 채점 실패($h, $SEL/holdout_$h.log)"
        done
    fi
    $PY - "$SEL" "$SELECT_RULE" "$MCMC_EMA" "$S2_EMA" "$MCFG" <<'PYEOF' || die "선택 기록 실패"
import json, os, sys, time
import numpy as np
sel, rule, mcmc, s2, mcfg = sys.argv[1:6]
rec = dict(rule=rule, candidates=dict(mcmc_sft_s0_ema=os.path.abspath(mcmc), stage2_ema=os.path.abspath(s2)), model_config=mcfg,
           decided_at=time.strftime("%Y-%m-%d %H:%M:%S"), data="navtrain 내부 보류(장면 해시 % 20 == 0), navtest·navhard 미사용")
if rule == "fixed":
    rec.update(init=os.path.abspath(mcmc), init_kind="mcmc_sft_s0_ema", reason="SELECT_RULE=fixed — 사용자 결정 U7(MCMC SFT 시드 0 EMA)")
else:
    st = {h: json.load(open(f"{sel}/b0_stats_holdout_{h}.json")) for h in ("mcmc", "s2")}
    tk = {h: np.load(f"{sel}/b0_tokens_holdout_{h}.npz") for h in ("mcmc", "s2")}
    a = dict(zip(map(str, tk["mcmc"]["tokens"]), tk["mcmc"]["epdms"])); b = dict(zip(map(str, tk["s2"]["tokens"]), tk["s2"]["epdms"]))
    assert set(a) == set(b) and len(a) == st["mcmc"]["n"] == st["s2"]["n"], "두 후보의 보류 토큰 집합이 다르다"
    d = np.array([a[t] - b[t] for t in sorted(a)], np.float64)
    m_mcmc, m_s2 = st["mcmc"]["epdms_mean"], st["s2"]["epdms_mean"]
    use_s2 = m_mcmc < m_s2
    rec.update(init=os.path.abspath(s2 if use_s2 else mcmc), init_kind="stage2_ema" if use_s2 else "mcmc_sft_s0_ema",
               reason="규칙(설계 §1 대체 규칙·결정 N-C5): MCMC 보류 평균 < 2단계 보류 평균이면 2단계 EMA, 아니면 MCMC SFT 시드 0",
               holdout=dict(n=int(len(d)), epdms_mean_mcmc=m_mcmc, epdms_mean_s2=m_s2, paired_diff_mean=float(d.mean()),
                            paired_diff_se=float(d.std(ddof=1) / np.sqrt(len(d))), ep_mean_mcmc=st["mcmc"]["ep_mean"], ep_mean_s2=st["s2"]["ep_mean"],
                            stop_rate_mcmc=st["mcmc"]["stop_rate"], stop_rate_s2=st["s2"]["stop_rate"],
                            note="보류 장면도 두 모델 학습에 쓰였다(학습 분포 위 적합도 비교, 진짜 보류 아님). 덤프는 결정적 DAF 순전파."))
tmp = f"{sel}/selection.json.tmp"
open(tmp, "w").write(json.dumps(rec, ensure_ascii=False, indent=1))
os.replace(tmp, f"{sel}/selection.json")
print(json.dumps(rec, ensure_ascii=False, indent=1))
PYEOF
    log "시작 체크포인트 선택: $(jget "$SEL/selection.json" init_kind) → $(jget "$SEL/selection.json" init)"
}
approval() {  # (k)
    if [ -f "$APPROVED" ]; then log "승인 파일 있음: $APPROVED"; return 0; fi
    if [ "$GRPO_WRITE_APPROVAL" != 1 ]; then log "승인 파일 없음 + GRPO_WRITE_APPROVAL=0 → 관문은 엄격 기준"; return 0; fi
    printf '%s\n' "$(date +%F) 체인 $0 작성(GRPO_WRITE_APPROVAL=1)." \
        "근거: 2026-11-09 19:34 사용자 결정(1시간 무응답 → 권장안, TODO.md 기록) — G2-2·G2-3c 판정 기준 변경(docs/c3_grpo_impl_log.md §8·§8.1) 승인." \
        "대상 INIT $INIT" "선택 기록 $SEL/selection.json" > "$APPROVED.tmp"
    mv "$APPROVED.tmp" "$APPROVED"
    log "승인 파일 작성: $APPROVED(대상 INIT $INIT)"
}
init_checks() {  # (i) 확정 INIT 로 CPU 시험·엄격 적재
    [ -f "$ROOTD/.init_checks_ok" ] && return 0
    GRPO_TEST_CKPT="$INIT" GRPO_TEST_CFG="$MCFG" CUDA_VISIBLE_DEVICES="" $PY $G/tests/run_cpu_tests_vz0_b32_20261112.py > "$ROOTD/cputest_init.log" 2>&1 \
        || die "CPU 단위 시험 실패($ROOTD/cputest_init.log)"
    strict_check "$MCFG" "$INIT"; strict_check "$TCFG" "$INIT"
    echo "$INIT" > "$ROOTD/.init_checks_ok"
}
gates() {
    select_phase
    load_init
    approval
    init_checks
    claim_dir "$GATES"
    dump "$GATES/dump_g1" hash_first:1000 "$INIT"
    if [ ! -f "$GATES/g1.json" ]; then
        log "G1(CPU 16 워커)"
        navsim $G/gate_score.py g1 --dump "$GATES/dump_g1/dump.npz" --out "$GATES" --workers 16 > "$GATES/g1.log" 2>&1 || die "G1 실패"
    fi
    dec=$(jget "$GATES/g1.json" decision)
    [ "$dec" = go ] || die "G1 no-go — 곡선 $GATES/g1.json 을 사용자에게 보고(방법 재검토)"
    kappa=$(jget "$GATES/g1.json" kappa)
    if [ ! -f "$GATES/g0_kernel.json" ]; then
        log "G0(학생, κ=$kappa)"
        ( source $NAVSIM_ENV_SH && export PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 && "$NAVSIM_PY" $G/sensitivity.py --metric-cache "$NAVSIM_EXP_ROOT/metric_cache_navtrain" \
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
        with_retry "G2-1·2·3" "$GATES/g2_123" $PY $G/g2_tests.py --model-config "$MCFG" --ckpt "$INIT" --out "$GATES/g2_123.json" --deterministic-daf
    fi
    G27="$PY $G/train_loop.py $GC/full_s0.py --model-config $MCFG --init-ckpt $INIT --gates-dir $GATES --sigma-ref 0.15 --no-b0 --smoke --max-steps 3 --hold-all-graphs --no-resume"
    if [ ! -f "$GATES/g2_7_on/mem_summary.json" ]; then
        claim_dir "$GATES/g2_7_on"; wait_gpu
        with_retry "G2-7 격리 켬" "$GATES/g2_7_on/run" $G27 --work-dir "$GATES/g2_7_on"
    fi
    if [ ! -f "$GATES/g2_7_off/rc" ]; then   # 격리 끔은 비교 기록만(메모리 부족 종료도 결과)
        claim_dir "$GATES/g2_7_off"; wait_gpu
        rc=0; run_gpu_job "$GATES/g2_7_off/run_gpu$GPU.log" $G27 --work-dir "$GATES/g2_7_off" --no-isolation || rc=$?
        echo "$rc" > "$GATES/g2_7_off/rc"; log "G2-7 격리 끔 rc=$rc(기록)"
    fi
    for v in b1 full; do
        [ -f "$GATES/g2_5_$v/sigma_ref_$( [ $v = b1 ] && echo B1 || echo Full ).json" ] && continue
        claim_dir "$GATES/g2_5_$v"
        wait_gpu
        with_retry "G2-5 σ_ref($v)" "$GATES/g2_5_$v/run" $PY $G/train_loop.py $GC/${v}_s0.py --model-config "$MCFG" --init-ckpt "$INIT" \
            --work-dir "$GATES/g2_5_$v" --gates-dir "$GATES" --no-b0 --measure-sigma-ref 10 --no-resume
    done
    cp "$GATES/g2_5_b1/sigma_ref.json" "$GATES/sigma_ref.json"
    check_gates
    log "=== 관문 완료: κ=$kappa, σ_ref=$(jget "$GATES/sigma_ref.json" sigma_ref) ==="
}
gates_phase() {  # (e) 관문 잠금을 잡은 체인만 select+gates, 다른 체인은 완료를 기다린다(잡던 체인이 죽으면 이어받음)
    while : ; do
        if gates_complete; then log "관문 완료 확인(gates_check.json passed)"; return 0; fi
        if [ "$DRY" = 1 ]; then log "[DRYRUN] 관문 미완료 — 실제 실행이면 관문 잠금을 잡고 select+gates 또는 900초 간격 대기"; return 0; fi
        if flock -n 6; then gates; flock -u 6; return 0; fi
        log "다른 체인이 select+gates 진행 중 → 900초 뒤 다시 확인"; sleep 900
    done
}
eval_one() {  # $1 체크포인트 $2 출력 $3 navtest|navhard [$4=busy_ok]
    local ck=$1 out=$2 kind=$3 busy_ok=${4:-}
    claim_dir "$out"
    exec 8>"$out/.grpo_eval.lock"   # (g) run_eval 의 .eval.lock 과 다른 이름
    if ! flock -n 8; then
        exec 8>&-
        [ -n "$busy_ok" ] && { log "$out 는 다른 체인이 평가 중 — 넘어감"; return 0; }
        die "$out 평가가 다른 체인에서 실행 중(.grpo_eval.lock)"
    fi
    if [ ! -f "$out/.load_ok" ]; then
        CUDA_VISIBLE_DEVICES="" $PY $G/check_load.py --config "$TCFG" --ckpt "$ck" > "$out/check_load.log" 2>&1 \
            || die "$ck 가 $TCFG 모델에 엄격 적재되지 않는다($out/check_load.log)"
        touch "$out/.load_ok"
    fi
    if [ "$kind" = navtest ]; then
        if [ ! -f "$out/.infer_done" ]; then
            wait_gpu
            # (f) 결정적 평가 — 이 명령에만 HIPAD_DAF_DETERMINISTIC=1, cudnn_benchmark=False. 잠금 fd 는 자식에 넘기지 않는다
            HIPAD_DAF_DETERMINISTIC=1 run_eval "$TCFG" "$ck" "$out" "${EVAL_EXTRA[@]}" 4>&- 5>&- 6>&- 7>&- 8>&- || die "$out 추론 실패"
            [ -f "$out/navsim_pred.pkl" ] || die "$out/navsim_pred.pkl 없음"
            touch "$out/.infer_done"
        fi
        if [ ! -f "$out/.epdms_done" ]; then
            log "EPDMS 채점(워커 8) → $out/epdms"
            ( source $NAVSIM_ENV_SH && bash tools/navsim/run_navsim_eval_cpu8.sh "$out/navsim_pred.pkl" "$out/epdms" "$INFOS" ) 4>&- 5>&- 6>&- 7>&- 8>&- \
                || die "$out EPDMS 실패"
            touch "$out/.epdms_done"
        fi
    elif [ ! -f "$out/.navhard_done" ]; then   # navhard — 평가 전용(선택·튜닝 금지)
        wait_gpu
        CUDA_VISIBLE_DEVICES=$GPU bash $NAVHARD_SH "$TCFG" "$ck" "${out}_navhard" 4>&- 5>&- 6>&- 7>&- 8>&- || die "${out}_navhard 실패"
        touch "$out/.navhard_done"
    fi
    exec 8>&-
}
pick_lock() {  # $1 런 → 런별 잠금(fd 5). 0 = 잡음
    exec 5>"$ROOTD/runs/.$1.pick.lock"
    flock -n 5 && return 0
    exec 5>&-; log "$1 는 다른 체인이 진행 중 — 넘어감"; return 1
}
train_one() {  # $1 런
    local r=$1 wd=$ROOTD/runs/$1 rc=0
    claim_dir "$wd"
    if [ -f "$wd/DONE" ] || [ -f "$wd/G3_STOP.json" ]; then log "$r 학습 이미 끝남"; return 0; fi
    wait_gpu
    with_retry "학습 $r" "$wd/train_gpu$GPU" $PY $G/train_loop.py $GC/$r.py --model-config "$MCFG" --init-ckpt "$INIT" --work-dir "$wd" \
        --gates-dir "$GATES" || rc=$?
    [ "$rc" = 3 ] && log "$r: G3 중단(기록 — 중단 시점 EMA 를 평가, 표에 'G3 중단' 표시)" || log "$r 학습 완료"
    [ -f "$wd/final_ema.pth" ] || die "$wd/final_ema.pth 없음"
}
runs_pass() {  # $1 = train|train_eval|navhard
    local what=$1 r
    claim_dir "$ROOTD/runs"; claim_dir "$EVD"
    for r in $RUNS; do
        pick_lock "$r" || continue
        case "$what" in
            train) train_one "$r" ;;
            train_eval) train_one "$r"; eval_one "$ROOTD/runs/$r/final_ema.pth" "$EVD/$r" navtest ;;
            navtest) [ -f "$ROOTD/runs/$r/final_ema.pth" ] || { log "$r final_ema.pth 없음 — 넘어감"; exec 5>&-; continue; }
                     eval_one "$ROOTD/runs/$r/final_ema.pth" "$EVD/$r" navtest ;;
            navhard) [ -f "$EVD/$r/.epdms_done" ] || { log "$r navtest 평가 전 — navhard 넘어감"; exec 5>&-; continue; }
                     eval_one "$ROOTD/runs/$r/final_ema.pth" "$EVD/$r" navhard ;;
        esac
        exec 5>&-
    done
}
stats() {
    declare -A NM=([full]=Full [b1]=B1 [b2]=B2 [r]=R [p]=P [aa]=A-a [ab]=A-b [ad]=A-d [c1]=C1 [c2]=C2)
    declare -A SP=()
    local stopped="" r b csv
    for r in $ALL_RUNS; do
        b=${r%_s*}; csv=$(ls -t $EVD/$r/epdms/*.csv 2>/dev/null | head -1); [ -n "$csv" ] || die "$r CSV 없음"
        SP[${NM[$b]}]="${SP[${NM[$b]}]:+${SP[${NM[$b]}]},}$csv"
        [ -f "$ROOTD/runs/$r/G3_STOP.json" ] && stopped="$stopped ${NM[$b]}"
    done
    local args=(); for k in "${!SP[@]}"; do args+=("$k=${SP[$k]}"); done
    $PY $G/bootstrap_stats.py --runs "${args[@]}" --infos "$INFOS" --out "$EVD/stats.json" --g3-stopped $stopped | tee "$EVD/stats.log"
}
all_navtest_done() { local r; for r in $ALL_RUNS; do [ -f "$EVD/$r/.epdms_done" ] || return 1; done; }

# ---------------------------------------------------------------- 대기·실행
if [ "$MODE" != stats ]; then
    wait_until "MCMC SFT 시드 $SFT_SEED 출력(EMA·표식·평가 끝·정답 파일)" 1800 sft_ready
    wait_until "GPU$GPU 비어 있음(MCMC 체인 종료 포함)" 600 gpu_free
fi
if [ "$DRY" = 1 ]; then
    [ -f "$SEL/selection.json" ] && log "[DRYRUN] 선택 기록 있음: $(jget "$SEL/selection.json" init)" || log "[DRYRUN] 선택 기록 없음 — select 단계에서 정함(SELECT_RULE=$SELECT_RULE)"
    gates_phase
    log "=== DRYRUN 끝: 폴더·잠금 없이 종료 ==="; exit 0
fi
case "$MODE" in
    select) flock -n 6 || die "다른 체인이 select+gates 진행 중"; select_phase ;;
    gates)  flock -n 6 || die "다른 체인이 select+gates 진행 중"; gates ;;
    runs)   wait_until "관문 완료" 900 gates_complete; load_init; init_checks; check_gates; runs_pass train ;;
    eval)   load_init; runs_pass navtest; eval_one "$INIT" "$EVD/b0" navtest busy_ok
            if [ "$EVAL_NAVHARD" = 1 ]; then runs_pass navhard; if [ -f "$EVD/b0/.epdms_done" ]; then eval_one "$INIT" "$EVD/b0" navhard busy_ok; fi; fi ;;
    stats)  stats ;;
    all)
        gates_phase
        load_init; init_checks; check_gates
        runs_pass train_eval
        eval_one "$INIT" "$EVD/b0" navtest busy_ok
        if [ "$EVAL_NAVHARD" = 1 ]; then runs_pass navhard; if [ -f "$EVD/b0/.epdms_done" ]; then eval_one "$INIT" "$EVD/b0" navhard busy_ok; fi; fi
        if all_navtest_done; then
            exec 4>"results/.grpo_navsim_${TAG}_stats.lock"
            if flock -n 4; then [ -f "$EVD/stats.json" ] || stats; else log "stats 는 다른 체인이 계산 중"; fi
            exec 4>&-
        else
            log "12 런 navtest 평가가 아직 다 끝나지 않음(다른 GPU 체인 진행 중일 수 있음) — stats 는 마지막 체인이 계산"
        fi ;;
esac
log "=== MODE=$MODE 완료(GPU$GPU) ==="
