#!/bin/bash
# 수정(2026-11-18): 새 체인(기동하지 않음 — 사용자 독립 검토 2 회 뒤 사용자가 기동) — NAVSIM 최종 모델(안전 가중 GRPO + 안전 필터)에 시드 2 를 더해 3 시드 평균.
#   설명·시드 0/1 스크립트와의 차이 전부: docs/navsim_seed2_20261118.md.
#   시드 0/1 을 만든 스크립트(모두 무수정, 읽기만):
#     ① GRPO 학습 + 결정적 navtest/navhard 평가  scripts/navsim/grpo_navsim_safe_20261116.sh (GPU1 → full_s0, GPU3 → full_s1)
#     ② 안전 판정 헤드(시드 0)  scripts/navsim/run_safety_feature_dump_safe_20261117.sh + run_safety_heads_safe_20261117.sh
#        안전 판정 헤드(시드 1)  scripts/navsim/run_safety_s1_20261117.sh
#     ③ 필터 적용·공식 채점      scripts/navsim/run_safety_filter_apply_20261117.sh
#   이 체인 = ①②③ 을 시드 2 하나에 대해 GPU3 한 장에서 순서대로. 레시피는 같고 시드만 다르다. 처리량 설정만 바뀐다(결과 불변 근거는 문서 §3):
#     - GPU3 을 의사 센서 학습(PGID 3226891, 약 38 GB)과 **공유**: "GPU 비어 있음" 대기 대신 "GPU3 여유 VRAM ≥ 45 GB" 대기(10 분 간격).
#     - GPU0·1·2 금지: CUDA_VISIBLE_DEVICES=3 고정(+ PCI_BUS_ID 순서), GPU0/1 허용 스위치(HIPAD_ALLOW_GPU0, GRPO_ALLOW_GPU) 해제,
#       각 GPU 작업 실행 중 감시(120 초): 이 체인 프로세스 그룹이 GPU3 이 아닌 GPU 에 잡히면 그 그룹을 끝내고 체인 정지.
#     - CPU: OMP_NUM_THREADS=MKL_NUM_THREADS=4, 데이터로더 워커 6(GRPO config workers=6, test.py data.workers_per_gpu=6, 덤프 --workers 6),
#       GRPO 채점 서버 워커 SCORE_WORKERS(기본 6, 시드 0/1 은 16), 라벨 채점 워커 6(시드 0/1 12), EPDMS 채점 THREADS=6(시드 0/1 8).
#       CPU 전용 안전 헤드 단계(학습·규칙 탐색·보류 평가·적용)는 시드 0/1 과 같은 torch 스레드 수(12·12·기본·8)를 그대로 쓰되
#       taskset 으로 4 코어(SEED2_CPU_PIN, 기본 124-127)에 묶는다 — 스레드 수가 같아 수치 경로가 같고 CPU 사용은 4 코어 이하.
#   τ·δ: 시드 1 과 같이 navtrain 보정 분할에서 규칙 A 를 다시 고르되(rule_search, **보고 전용**), 적용은 고정 규칙 A τ 0.2 δ 0.1
#     (사용자 지시 11-18; 시드 0·1 이 고른 값과 같음). 보류 5,000 창 평가 1 회도 적용 규칙(고정)으로(보고 전용).
#   출력(모두 새 폴더, 표식 .chain_navsim_seed2_20261118 — 표식 없는 기존 폴더는 쓰지 않는다):
#     results/grpo_navsim_safe_20261116/runs/full_s2/                  GRPO (final_ema.pth)
#     evaluation/grpo_navsim_safe_20261116/full_s2{,_navhard,_safetyfilter,_navhard_safetyfilter}/
#     results/navsim_safety_scorer_safe_s2_20261118/                   특징 덤프·라벨·헤드·규칙
#     results/navsim_safety_filter_apply_s2_20261118/                  navtest·navhard 덤프·적용 로그
#     results/navsim_seed2_20261118/{chain.log, three_seed_mean.{json,md}, smoke/}
#   사용:
#     건식(폴더·잠금·GPU 없음): CHAIN_DRYRUN=1 bash scripts/navsim/run_navsim_seed2_20261118.sh
#     스모크(GPU3 수 분, results/navsim_seed2_20261118/smoke/ 에만 씀): CHAIN_SMOKE=1 bash scripts/navsim/run_navsim_seed2_20261118.sh
#     본 실행(사용자 승인 뒤):
#       cd /home1/irteam/data-vol1/src/HiP-AD_refactor && mkdir -p results/navsim_seed2_20261118 && \
#       setsid nohup bash scripts/navsim/run_navsim_seed2_20261118.sh > results/navsim_seed2_20261118/chain.nohup.log 2>&1 < /dev/null &
#   재실행하면 끝난 단계(표식 파일)는 건너뛰고 이어간다. GRPO 는 시그널 종료만 latest.pth 에서 재개(시드 0/1 체인과 같음).
set -uo pipefail
CHAIN_ROOT=/home1/irteam/data-vol1/src/HiP-AD_refactor
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1 || { echo "hipad_env.sh source 실패"; exit 1; }
cd "$CHAIN_ROOT" || exit 1
# CPU 상한을 common.sh 보다 먼저 정한다(common.sh 는 이미 정한 값을 유지)
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
source scripts/common.sh
set -uo pipefail
unset HIPAD_DAF_DETERMINISTIC HIPAD_ALLOW_GPU0 GRPO_ALLOW_GPU HEADROOM_ALLOW_GPU   # 학습에는 결정적 스위치 없음(시드 0/1 과 같음), GPU0/1 허용 스위치 해제
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=3 PYTHONPATH=.
GPU=3
DRY=${CHAIN_DRYRUN:-0}
SMOKE=${CHAIN_SMOKE:-0}
MAX_RETRY=${MAX_RETRY:-2}
MIN_FREE_GB=${MIN_FREE_GB:-45}
SCORE_WORKERS=${SCORE_WORKERS:-6}
LOADER_WORKERS=6
CPU_PIN=${SEED2_CPU_PIN:-124-127}
export THREADS=6                                      # run_navsim_eval_cpu8.sh·run_navhard_eval_cpu8.sh 채점 스레드(≤ 8)
[ "$SCORE_WORKERS" -ge 1 ] && [ "$SCORE_WORKERS" -le 16 ] || { echo "SCORE_WORKERS=$SCORE_WORKERS (1..16)"; exit 1; }
[ "$MIN_FREE_GB" -ge 45 ] || { echo "MIN_FREE_GB=$MIN_FREE_GB < 45 (사용자 하한)"; exit 1; }

RUN=full_s2
TAG=navsim_seed2_20261118
OWN_MARK=.chain_$TAG
C2=configs/navsim/v2_teacher/stage2
MCFG=$C2/mcmc_sft_vz0_b32/sft_mcmc.py
TCFG=$C2/test_e3_nuim_gtfilt_vz0_b32.py
GC=configs/navsim/v2_teacher/grpo_safe_20261116
OLD=results/grpo_navsim_vz0_b32_20261112
GATES=$OLD/gates
SELJ=$OLD/select/selection.json
APPROVED=results/.grpo_gate_criteria_approved_vz0_b32_20261112
GROOT=results/grpo_navsim_safe_20261116          # 시드 0/1 과 같은 상위 폴더(그 안에 새 하위 폴더 runs/full_s2 만 만든다)
EVD=evaluation/grpo_navsim_safe_20261116
WD=$GROOT/runs/$RUN
CK=$WD/final_ema.pth
SO=results/navsim_safety_scorer_safe_s2_20261118
AO=results/navsim_safety_filter_apply_s2_20261118
MO=results/navsim_seed2_20261118
NAVSIM_ENV_SH=scripts/navsim/navsim_env.sh
INFOS=data/infos/navsim_20261019/navsim_navtest.pkl
NH=data/infos/navsim_navhard_20261105
NH_INFOS=$NH/navsim_navhard_two_stage.pkl
HO=results/navsim_headroom_20261116/tokens_5000.npz
G=tools/navsim/grpo
SS=tools/navsim/safety_scorer
# 시드 1 체인과 같은 창 분할(보류 0..4999, 학습 5000..34999 를 같은 세 조각 경계로; train_heads 입력 순서도 같게)
WINDOWS=("heldout_0_5000 0 5000" "train_5000_11667 5000 6667" "train_11667_23334 11667 11667" "train_23334_35000 23334 11666")
TRAIN_DIRS=(train_5000_11667 train_11667_23334 train_23334_35000)
FIXED_TAU=0.2
FIXED_DELTA=0.1

LOGF=/dev/null
if [ "$DRY" != 1 ]; then mkdir -p "$MO"; LOGF=$MO/chain.log; [ "$SMOKE" = 1 ] && LOGF=$MO/smoke_chain.log; fi
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOGF"; }
die() { log "[중단] $*"; [ "$DRY" = 1 ] || echo "SEED2_CHAIN_FAILED" >> "$LOGF"; exit 1; }
if [ "$DRY" != 1 ]; then
    # 잠금 실패는 실행 중인 체인 로그에 실패 표식을 남기지 않는다(die 대신 화면 출력만)
    exec 7>"results/.${TAG}.lock"; flock -n 7 || { echo "[중단] 이 체인이 이미 실행 중(results/.${TAG}.lock)"; exit 1; }
fi

# ---------------------------------------------------------------- GPU 가드
assert_gpu3() {
    [ "$CUDA_VISIBLE_DEVICES" = 3 ] && [ "$CUDA_DEVICE_ORDER" = PCI_BUS_ID ] || die "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES — GPU3 만"
    [ -z "${HIPAD_ALLOW_GPU0:-}" ] && [ -z "${GRPO_ALLOW_GPU:-}" ] || die "GPU0/1 허용 스위치가 켜져 있다"
}
free_mib() { nvidia-smi -i $GPU --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }
need_vram() {  # GPU3 여유 VRAM ≥ MIN_FREE_GB 일 때까지 10 분 간격 대기(공유 — 비기를 기다리지 않음)
    local what=$1 f
    assert_gpu3
    while : ; do
        f=$(free_mib) || die "nvidia-smi 실패"
        [ -n "$f" ] || die "GPU$GPU 여유 메모리 판독 실패"
        if [ "$f" -ge $((MIN_FREE_GB * 1024)) ]; then log "[VRAM] $what: GPU$GPU 여유 ${f} MiB ≥ ${MIN_FREE_GB} GiB → 시작"; return 0; fi
        if [ "$DRY" = 1 ]; then log "[DRYRUN] $what: GPU$GPU 여유 ${f} MiB < ${MIN_FREE_GB} GiB(실제 실행이면 600 초 간격 대기)"; return 0; fi
        log "[VRAM] $what: GPU$GPU 여유 ${f} MiB < ${MIN_FREE_GB} GiB → 600 초 뒤 다시"; sleep 600
    done
}
guard_watch() {  # $1 = 감시할 프로세스 그룹. 그 그룹의 PID 가 GPU3 아닌 GPU 의 compute app 에 보이면 그룹 종료 + 표식
    local pg=$1 bus3 line pid bus
    bus3=$(nvidia-smi -i $GPU --query-gpu=pci.bus_id --format=csv,noheader | head -1)
    while kill -0 -- -"$pg" 2>/dev/null; do
        while IFS=, read -r pid bus; do
            pid=${pid// /}; bus=${bus// /}
            [ -n "$pid" ] || continue
            [ "$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d ' ')" = "$pg" ] || continue
            if [ "$bus" != "$bus3" ]; then
                echo "[$(date '+%F %T')] [GPU 가드] PID $pid(그룹 $pg)가 GPU3($bus3) 아닌 $bus 사용 → 그룹 종료" >> "$LOGF"
                touch "$MO/.gpu_guard_tripped"; kill -TERM -- -"$pg" 2>/dev/null; sleep 10; kill -KILL -- -"$pg" 2>/dev/null; return
            fi
        done < <(nvidia-smi --query-compute-apps=pid,gpu_bus_id --format=csv,noheader 2>/dev/null)
        sleep 120
    done
}
run_gpu_job() {  # 시드 0/1 체인과 같음(setsid 그룹으로 띄우고 끝나면 그 그룹만 정리) + GPU 가드 감시
    local lg=$1; shift
    local TP WP rc=0
    assert_gpu3
    setsid "$@" > "$lg" 2>&1 < /dev/null 7>&- 8>&- &
    TP=$!
    guard_watch "$TP" & WP=$!
    wait $TP || rc=$?
    kill -TERM -- -"$TP" 2>/dev/null || true; sleep 10; kill -KILL -- -"$TP" 2>/dev/null || true
    kill "$WP" 2>/dev/null; wait "$WP" 2>/dev/null
    [ -f "$MO/.gpu_guard_tripped" ] && die "GPU 가드 작동($lg) — GPU3 아닌 GPU 사용 감지"
    return $rc
}
with_retry() {  # 시드 0/1 체인과 같음: 시그널 종료(rc ≥ 128)만 재시도(train_loop 가 latest.pth 에서 재개)
    local name=$1 pre=$2; shift 2
    local try=0 rc lg
    while : ; do
        lg="${pre}_try${try}_$(date +%m%d_%H%M%S).log"
        need_vram "$name"
        log "$name (GPU$GPU, try $try) → $lg"
        rc=0; run_gpu_job "$lg" "$@" || rc=$?
        [ "$rc" = 0 ] && return 0
        [ "$rc" = 3 ] && return 3
        [ "$rc" -ge 128 ] || die "$name 실패 rc=$rc — 결정적 실패로 보고 정지($lg)"
        try=$((try + 1)); [ $try -gt "$MAX_RETRY" ] && die "$name 재시도 초과($lg)"
        log "$name 시그널 종료 rc=$rc → 60 초 뒤 재개"; sleep 60
    done
}
claim_dir() {
    local d=$1
    if [ -e "$d" ] && [ ! -f "$d/$OWN_MARK" ]; then die "$d 가 이미 있고 이 체인이 만든 폴더가 아니다(표식 $OWN_MARK 없음) — 쓰지 않음"; fi
    [ "$DRY" = 1 ] && return 0
    mkdir -p "$d"; [ -f "$d/$OWN_MARK" ] || echo "$(date) $0 pid $$ GPU$GPU" > "$d/$OWN_MARK"
}
jget() { $PY -c "import json,sys;print(json.load(open(sys.argv[1]))[sys.argv[2]])" "$1" "$2"; }
cpu4() { OMP_WAIT_POLICY=PASSIVE CUDA_VISIBLE_DEVICES="" taskset -c "$CPU_PIN" "$@"; }   # CPU 전용 단계: 4 코어에 묶음(스레드 수는 그대로)

# ---------------------------------------------------------------- 0) 정적 검사(시드 0/1 체인과 같은 항목 + 시드 2 config)
log "=== NAVSIM 시드 2 체인 RUN=$RUN DRYRUN=$DRY SMOKE=$SMOKE GPU$GPU(공유, 여유 ≥ ${MIN_FREE_GB} GiB) 채점 워커 $SCORE_WORKERS CPU 고정 $CPU_PIN ==="
assert_gpu3
for f in "$MCFG" "$TCFG" "$GC/grpo_base.py" "$GC/$RUN.py" "$GC/full_s1.py" "$SELJ" "$APPROVED" "$HO" \
         "$GATES/g1.json" "$GATES/sigma_ref.json" "$GATES/g0_kernel.json" "$GATES/b0_stats.json" "$GATES/mu_ref.npz" "$GATES/gates_check.json" \
         "$NH_INFOS" "$NH/teacher_map_navhard.pkl" "$NH/navsim_ego_input_navhard.pkl" "$INFOS"; do
    [ -e "$f" ] || die "없음: $f"
done
command -v taskset >/dev/null || die "taskset 없음"
taskset -c "$CPU_PIN" true || die "SEED2_CPU_PIN=$CPU_PIN 이 이 컨테이너 cpuset 밖"
INIT=$(jget "$SELJ" init)
[ -f "$INIT" ] || die "INIT 없음: $INIT"
grep -qx "대상 INIT $INIT" "$APPROVED" || die "승인 파일 $APPROVED 의 INIT 이 $INIT 가 아니다"
[ "$(jget "$GATES/gates_check.json" passed)" = True ] || die "$GATES/gates_check.json passed 아님"
CUDA_VISIBLE_DEVICES="" $PY - "$GC/$RUN.py" "$GC/full_s1.py" "$GC/full_s0.py" <<'PYEOF' || die "config 검사 실패(위 출력)"
import sys
sys.path.insert(0, "tools/navsim/grpo")
import train_loop as TL
new, s1, s0 = (TL.load_grpo(p, [], False) for p in sys.argv[1:4])
diff = {k for k in set(new) | set(s1) if new.get(k) != s1.get(k)}
assert diff == {"seed", "workers"}, diff
assert {k for k in set(s0) | set(s1) if s0.get(k) != s1.get(k)} == {"seed"}
assert (new["seed"], new["workers"], s1["workers"]) == (2, 6, 12), (new["seed"], new["workers"], s1["workers"])
assert new["reward_weights"] == dict(ep=5.0, ttc=10.0, lk=2.0, hc=2.0, ec=5.0), new["reward_weights"]
assert (new["variant"], new["bc_target"], new["steps"], new["M"], new["G"], new["micro_batch"], new["accum"], new["lr"],
        new["lambda_bc"], new["lambda_cls"], new["score_workers"]) == ("Full", "sft", 3000, 4, 8, 8, 6, 1e-5, 0.1, 0.5, 16), new
print(f"config 검사 통과: {sys.argv[1]} = {sys.argv[2]} 에서 seed 1→2, workers 12→6 만 다름 (reward_weights {new['reward_weights']})")
PYEOF
grep -q "def weighted_reward" $G/advantage.py && grep -q "ec_req" tools/navsim/grpo_scorer.py && grep -q "GRPO_OPTIONAL" $G/train_loop.py \
    || die "보상 가중 소스 수정 미적용(docs/grpo_navsim_safe_20261116.diff)"
HIPAD_DAF_DETERMINISTIC=1 CUDA_VISIBLE_DEVICES="" $PY - <<'PYEOF' > /dev/null 2>&1 || die "결정적 커널 스위치 확인 실패(mmdet3d_plugin/ops/daf_det)"
import os, sys
from mmdet3d_plugin.ops import deformable_aggregation as D
assert os.environ.get("HIPAD_DAF_DETERMINISTIC") == "1"
D._daf_det_forward()
assert any("daf_det" in m for m in sys.modules)
PYEOF
( source $NAVSIM_ENV_SH
  [ -x "${NAVSIM_PY:-}" ] && ls "$NAVSIM_EXP_ROOT/metric_cache_navtrain"/metadata/*.csv >/dev/null 2>&1 \
      && ls "${NAVSIM_METRIC_CACHE:-/nonexistent}"/metadata/*.csv >/dev/null 2>&1 ) || die "NAVSIM 채점 환경 확인 실패"
[ -f data/navsim/grpo/pdm_centerlines_navtrain/index.json ] || die "PDM 중심선 없음"
CUDA_VISIBLE_DEVICES="" $PY tools/navsim/extract_teacher_cache_navhard.py --verify --out_root "$(realpath data/navsim/laq_cache_navhard)" > /dev/null 2>&1 \
    || die "navhard 교사 캐시 불완전"
for s in 0 1; do   # 3 시드 평균에 쓸 시드 0/1 결과가 다 있는지(읽기 전용)
    for d in full_s$s full_s${s}_navhard full_s${s}_safetyfilter full_s${s}_navhard_safetyfilter; do ls $EVD/$d/epdms/*.csv >/dev/null 2>&1 || die "시드 $s 결과 없음: $EVD/$d/epdms"; done
done
for d in "$WD" "$EVD/$RUN" "$EVD/${RUN}_navhard" "$EVD/${RUN}_safetyfilter" "$EVD/${RUN}_navhard_safetyfilter" "$SO" "$AO"; do
    if [ -e "$d" ] && [ ! -f "$d/$OWN_MARK" ]; then die "$d 가 이미 있고 이 체인이 만든 폴더가 아니다"; fi
done
CUDA_VISIBLE_DEVICES="" $PY $G/check_load.py --config "$MCFG" --ckpt "$INIT" > /dev/null || die "엄격 적재 실패: $MCFG ← $INIT"
CUDA_VISIBLE_DEVICES="" $PY $G/check_load.py --config "$TCFG" --ckpt "$INIT" > /dev/null || die "엄격 적재 실패: $TCFG ← $INIT"
log "정적 검사 통과: INIT = $INIT (시드 0·1 과 같은 MCMC SFT 시드 0 EMA)"

if [ "$DRY" = 1 ]; then
    GRPO_TEST_CKPT="$INIT" GRPO_TEST_CFG="$MCFG" CUDA_VISIBLE_DEVICES="" $PY $G/tests/run_cpu_tests_vz0_b32_20261112.py 2>&1 | tail -n 2
    [ "${PIPESTATUS[0]}" = 0 ] || die "CPU 단위 시험 실패"
    CUDA_VISIBLE_DEVICES="" $PY $G/tests/test_safe_reward_cfg_20261116.py 2>&1 | grep -v -i warn | tail -n 3
    [ "${PIPESTATUS[0]}" = 0 ] || die "보상 가중 config 시험 실패"
    TD=$(mktemp -d)   # 채점 스크립트 DRY 는 출력 폴더를 만든다 → 저장소 밖 임시 폴더
    ( source $NAVSIM_ENV_SH && DRY=1 bash tools/navsim/run_navsim_eval_cpu8.sh $EVD/full_s1/navsim_pred.pkl $TD/t "$INFOS" > $TD/t.log 2>&1 ) \
        || die "navtest 채점 hydra 조립 실패($TD/t.log)"
    ( DRY=1 bash scripts/navsim/run_navhard_eval_cpu8.sh $EVD/full_s1_navhard/navsim_pred.pkl $TD/h "$NH_INFOS" > $TD/h.log 2>&1 ) \
        || die "navhard 채점 hydra 조립 실패($TD/h.log)"
    grep -q "threads_per_node: $THREADS" $TD/t.log && grep -q "threads_per_node: $THREADS" $TD/h.log || die "채점 스레드 $THREADS 미반영"
    log "채점 hydra 조립 통과(navtest·navhard, threads_per_node=$THREADS)"; rm -rf "$TD"
    need_vram "건식 확인"
    log "=== DRYRUN 끝: 폴더·잠금·GPU 사용 없이 종료 ==="; exit 0
fi

# ---------------------------------------------------------------- 스모크(GPU3 수 분, $MO/smoke 에만 씀)
if [ "$SMOKE" = 1 ]; then
    SM=$MO/smoke_$(date +%m%d_%H%M%S); mkdir -p "$SM"
    log "[스모크] 출력 $SM"
    # (a) GRPO 2 step: full_s2 config(seed 2, workers 6) + 채점 워커 $SCORE_WORKERS, GPU3 공유
    with_retry "스모크 GRPO 2 step" "$SM/grpo" $PY $G/train_loop.py $GC/$RUN.py --model-config "$MCFG" --init-ckpt "$INIT" \
        --work-dir "$SM/grpo_wd" --gates-dir "$GATES" --smoke --max-steps 2 --score-workers "$SCORE_WORKERS" --no-resume \
        || die "스모크 GRPO 실패"
    [ -f "$SM/grpo_wd/final_ema.pth" ] || die "스모크 GRPO final_ema.pth 없음"
    CUDA_VISIBLE_DEVICES="" $PY $G/check_load.py --config "$TCFG" --ckpt "$SM/grpo_wd/final_ema.pth" > "$SM/check_load.log" 2>&1 || die "스모크 ckpt 엄격 적재 실패"
    log "[스모크] GRPO 2 step 통과: $(tail -n 1 "$SM/grpo_wd/log.jsonl" | cut -c1-160)"
    # (b) 시드 1 체크포인트로 navtest 앞 3 장면 덤프(워커 6, GPU3 공유) → 시드 1 기준 pkl 과 비트 일치 → 고정 규칙 json 으로 적용
    #     → 시드 1 의 실제 필터 결과(full_s1_safetyfilter, 같은 τ 0.2 δ 0.1)와 같은 token 에서 비트 동일한지 확인
    CK1=$GROOT/runs/full_s1/final_ema.pth; H1=results/navsim_safety_scorer_safe_s1_20261117
    need_vram "스모크 덤프"
    run_gpu_job "$SM/dump.log" env HIPAD_DAF_DETERMINISTIC=1 HEADROOM_ALLOW_GPU=3 $PY $SS/dump_eval_split.py $TCFG $CK1 \
        --ref-pred $EVD/full_s1/navsim_pred.pkl --out "$SM/navtest_dump" --workers $LOADER_WORKERS --limit-scenes 3 || die "스모크 덤프 실패($SM/dump.log)"
    $PY -c "import json;json.dump(dict(rule='A',params=dict(tau=$FIXED_TAU,delta=$FIXED_DELTA)),open('$SM/rule_applied.json','w'))"
    cpu4 $PY $SS/apply_split.py --modes-dir "$SM/navtest_dump" --ref-pred $EVD/full_s1/navsim_pred.pkl --heads $H1/heads_x/heads.pt \
        --rule-json "$SM/rule_applied.json" --out-dir "$SM/navtest_apply" --allow-partial > "$SM/apply.log" 2>&1 || die "스모크 적용 실패($SM/apply.log)"
    CUDA_VISIBLE_DEVICES="" $PY - "$SM/navtest_apply/navsim_pred.pkl" "$EVD/full_s1_safetyfilter/navsim_pred.pkl" <<'PYEOF' | tee -a "$LOGF" || die "스모크: 시드 1 필터 결과와 불일치"
import pickle, sys, numpy as np
a, b = pickle.load(open(sys.argv[1], "rb")), pickle.load(open(sys.argv[2], "rb"))
same = [t for t in a if t in b and np.array_equal(np.asarray(a[t]), np.asarray(b[t]))]
assert len(a) > 0 and len(same) == len(a), (len(a), len(same))
print(f"[스모크] 고정 규칙 A τ0.2 δ0.1 적용 결과 = 시드 1 실제 필터 결과(token {len(a)} 개 비트 동일)")
PYEOF
    # (c) 3 시드 평균 파서(시드 2 자리에 시드 1 폴더 — 값은 의미 없음)
    CUDA_VISIBLE_DEVICES="" $PY $SS/seed_mean_3seed_20261118.py --eval-root $EVD --seeds 0 1 2 --alias 2=1 --out-prefix "$SM/three_seed_mean_alias" \
        | tee -a "$LOGF" || die "스모크 평균 파서 실패"
    log "=== 스모크 끝: $SM ==="; exit 0
fi

# ---------------------------------------------------------------- 1) GRPO 학습(시드 2)
claim_dir "$WD"
if [ ! -f "$WD/.cputest_ok" ]; then
    GRPO_TEST_CKPT="$INIT" GRPO_TEST_CFG="$MCFG" CUDA_VISIBLE_DEVICES="" $PY $G/tests/run_cpu_tests_vz0_b32_20261112.py > "$WD/cputest.log" 2>&1 \
        || die "CPU 단위 시험 실패($WD/cputest.log)"
    CUDA_VISIBLE_DEVICES="" $PY $G/tests/test_safe_reward_cfg_20261116.py >> "$WD/cputest.log" 2>&1 || die "보상 가중 config 시험 실패($WD/cputest.log)"
    touch "$WD/.cputest_ok"
fi
if [ -f "$WD/DONE" ] || [ -f "$WD/G3_STOP.json" ]; then
    log "$RUN 학습 이미 끝남"
else
    rc=0
    with_retry "학습 $RUN" "$WD/train_gpu$GPU" $PY $G/train_loop.py $GC/$RUN.py --model-config "$MCFG" --init-ckpt "$INIT" --work-dir "$WD" \
        --gates-dir "$GATES" --score-workers "$SCORE_WORKERS" || rc=$?
    [ "$rc" = 3 ] && log "$RUN: G3 중단(시드 0/1 과 같은 규칙 — 중단 시점 EMA 를 평가, 표에 'G3 중단' 표시)" || log "$RUN 학습 완료"
fi
[ -f "$CK" ] || die "$CK 없음"

# ---------------------------------------------------------------- 2) 결정적 navtest·navhard 평가(시드 0/1 체인 eval_one 과 같은 절차)
eval_navtest() {
    local out=$EVD/$RUN
    claim_dir "$out"
    if [ ! -f "$out/.load_ok" ]; then
        CUDA_VISIBLE_DEVICES="" $PY $G/check_load.py --config "$TCFG" --ckpt "$CK" > "$out/check_load.log" 2>&1 || die "$CK 엄격 적재 실패"
        touch "$out/.load_ok"
    fi
    if [ ! -f "$out/.infer_done" ]; then
        need_vram "navtest 추론"
        run_gpu_job "$out/infer_chain.log" env HIPAD_DAF_DETERMINISTIC=1 bash -c 'source scripts/common.sh; run_eval "$@"' _ \
            "$TCFG" "$CK" "$out" cudnn_benchmark=False data.workers_per_gpu=$LOADER_WORKERS || die "$out 추론 실패"
        [ -f "$out/navsim_pred.pkl" ] || die "$out/navsim_pred.pkl 없음"
        touch "$out/.infer_done"
    fi
    if [ ! -f "$out/.epdms_done" ]; then
        log "navtest EPDMS 채점(스레드 $THREADS) → $out/epdms"
        ( source $NAVSIM_ENV_SH && bash tools/navsim/run_navsim_eval_cpu8.sh "$out/navsim_pred.pkl" "$out/epdms" "$INFOS" ) > "$out/epdms_chain.log" 2>&1 7>&- \
            || die "$out EPDMS 실패($out/epdms_chain.log)"
        touch "$out/.epdms_done"
    fi
}
eval_navhard() {  # scripts/navsim/run_navhard_infer_det_20261112.sh(무수정)와 같은 단계. 다른 점: data.workers_per_gpu=6, THREADS=6
    local out=$EVD/${RUN}_navhard ncfg
    claim_dir "$out"
    ncfg=$out/navhard_test_cfg.py
    if [ ! -f "$out/.infer_done" ]; then
        CUDA_VISIBLE_DEVICES="" $PY tools/navsim/make_navhard_test_cfg.py --base "$TCFG" --out "$ncfg" \
            --infos "$NH_INFOS" --map "$NH/teacher_map_navhard.pkl" --cache_root data/navsim/laq_cache_navhard --jsonfile_prefix "$out" \
            --ego_input "$NH/navsim_ego_input_navhard.pkl" > "$out/make_cfg.log" 2>&1 || die "navhard config 생성 실패"
        need_vram "navhard 추론"
        run_gpu_job "$out/infer_chain.log" env HIPAD_DAF_DETERMINISTIC=1 bash -c 'source scripts/common.sh; run_eval "$@"' _ \
            "$ncfg" "$CK" "$out" cudnn_benchmark=False data.workers_per_gpu=$LOADER_WORKERS || die "navhard 추론 실패"
        [ -f "$out/navsim_pred.pkl" ] || die "$out/navsim_pred.pkl 없음"
        touch "$out/.infer_done"
    fi
    if [ ! -f "$out/.navhard_done" ]; then
        log "navhard 두 단계 EPDMS 채점(스레드 $THREADS) → $out/epdms"
        bash scripts/navsim/run_navhard_eval_cpu8.sh "$out/navsim_pred.pkl" "$out/epdms" "$NH_INFOS" > "$out/epdms_chain.log" 2>&1 7>&- \
            || die "navhard 채점 실패($out/epdms_chain.log)"
        touch "$out/.navhard_done"
    fi
}
eval_navtest
eval_navhard
log "GRPO 시드 2 평가 끝: navtest $(grep -h average_all_frames $EVD/$RUN/epdms/*.csv | awk -F, '{print $NF}'), navhard $(grep -h 'combined) =' $EVD/${RUN}_navhard/epdms/navhard_epdms.txt)"

# ---------------------------------------------------------------- 3) 안전 판정 헤드(시드 1 체인 run_safety_s1_20261117.sh 와 같은 단계)
claim_dir "$SO"
for w in "${WINDOWS[@]}"; do
    set -- $w; nm=$1; st=$2; cn=$3
    if [ ! -f "$SO/$nm/DONE" ]; then
        need_vram "특징 덤프 $nm"
        run_gpu_job "$SO/$nm.dump.log" env HIPAD_DAF_DETERMINISTIC=1 HEADROOM_ALLOW_GPU=3 $PY tools/navsim/headroom/dump_eval_features.py \
            $TCFG $CK --heldout-tokens $HO --workers $LOADER_WORKERS --out $SO/$nm --start $st --count $cn || die "특징 덤프 실패 $nm"
        [ -f "$SO/$nm/DONE" ] || die "$SO/$nm DONE 없음"
    fi
done
log "DUMP_DONE"
for w in "${WINDOWS[@]}"; do
    set -- $w; nm=$1
    [ -f $SO/$nm/score/scores.npz ] && continue
    ( source $NAVSIM_ENV_SH && $NAVSIM_PY tools/navsim/headroom/score_modes.py --modes $SO/$nm/modes.npz --out $SO/$nm/score --workers 6 ) \
        > $SO/$nm.score.log 2>&1 7>&- || die "라벨 채점 실패 $nm"
done
log "LABELS_DONE"
H=$SO/heads_x
if [ ! -f $H/heads.pt ]; then
    cpu4 $PY $SS/train_heads.py --extra --threads 12 --train "${TRAIN_DIRS[@]/#/$SO/}" --out $H > $SO/heads_x_train.log 2>&1 || die "헤드 학습 실패"
fi
if [ ! -f $SO/rule_search_x_A/rule_search.json ]; then
    cpu4 $PY $SS/rule_search.py --heads x=$H/heads.pt --only-rule A --out $SO/rule_search_x_A > $SO/rule_search_x_A.log 2>&1 || die "rule_search 실패"
fi
# 보정 분할 재선택(보고 전용) + 적용 규칙(고정 A τ0.2 δ0.1)과 그 보정 분할 행
CUDA_VISIBLE_DEVICES="" $PY - "$SO" "$FIXED_TAU" "$FIXED_DELTA" <<'PYEOF' | tee -a "$LOGF" || die "규칙 파일 작성 실패"
import json, sys
so, tau, delta = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
rs = json.load(open(f"{so}/rule_search_x_A/rule_search.json"))
c = rs["summary"]["chosen"]
json.dump(dict(chosen=c, criterion=rs["summary"].get("criterion"), note="보고 전용 — 적용하지 않음(적용 = rule_applied.json)"),
          open(f"{so}/rule_search_chosen_report.json", "w"), indent=1, ensure_ascii=False)
row = [r for r in rs["rows"] if r["heads"] == "x" and r["rule"] == "A" and r["params"] == dict(tau=tau, delta=delta)]
assert len(row) == 1, f"보정 분할 표에 A τ{tau} δ{delta} 행이 {len(row)} 개"
json.dump(dict(rule="A", params=dict(tau=tau, delta=delta), calib=row[0],
               note="고정 규칙(사용자 지시 2026-11-18, 시드 0·1 이 고른 값). 보정 분할 재선택 결과는 rule_search_chosen_report.json(보고 전용)"),
          open(f"{so}/rule_applied.json", "w"), indent=1, ensure_ascii=False)
same = c is not None and c["rule"] == "A" and c["params"] == dict(tau=tau, delta=delta)
print(f"[규칙] 적용 A τ{tau} δ{delta} (보정 EPDMS {row[0]['epdms']:.2f}, 덮어쓰기 {row[0]['override']:.3f}, 가능 {row[0]['feasible']}); "
      f"재선택 결과 {None if c is None else (c['rule'], c['params'])} → {'같음' if same else '다름(보고만, 적용은 고정값)'}")
PYEOF
if [ ! -f $SO/eval_heldout.json ]; then
    cpu4 $PY $SS/eval_heldout.py --heads $H/heads.pt --heldout $SO/heldout_0_5000 --rule-json $SO/rule_applied.json --gate safe \
        --out $SO/eval_heldout.json > $SO/eval_heldout.log 2>&1 || log "보류 평가 실패(보고 전용, 체인 계속)"
fi
echo "S2_SAFETY_DONE" >> "$LOGF"

# ---------------------------------------------------------------- 4) 필터 적용·공식 채점(run_safety_filter_apply_20261117.sh 의 job 과 같은 단계)
claim_dir "$AO"
apply_one() {  # $1 navtest|navhard
    local sp=$1 evd cfg new dump
    if [ $sp = navtest ]; then evd=$EVD/$RUN; cfg=$TCFG; new=$EVD/${RUN}_safetyfilter
    else evd=$EVD/${RUN}_navhard; cfg=$evd/navhard_test_cfg.py; new=$EVD/${RUN}_navhard_safetyfilter; fi
    dump=$AO/${sp}_s2_dump
    if [ ! -f $dump/DONE ]; then
        need_vram "필터 덤프 $sp"
        run_gpu_job "$AO/${sp}_s2_dump.log" env HIPAD_DAF_DETERMINISTIC=1 HEADROOM_ALLOW_GPU=3 $PY $SS/dump_eval_split.py $cfg $CK \
            --ref-pred $evd/navsim_pred.pkl --out $dump --workers $LOADER_WORKERS || die "$sp 덤프 실패(비트 불일치 포함 — $AO/${sp}_s2_dump.log)"
        [ -f $dump/DONE ] || die "$sp 덤프 DONE 없음"
    fi
    if [ ! -f $new/navsim_pred.pkl ]; then
        [ -e "$new" ] && die "$new 가 있는데 navsim_pred.pkl 없음 — 확인 필요(apply_split 은 빈 폴더만 받음)"
        cpu4 $PY $SS/apply_split.py --modes-dir $dump --ref-pred $evd/navsim_pred.pkl --heads $H/heads.pt --rule-json $SO/rule_applied.json \
            --out-dir $new --compare-dir $SO/heldout_0_5000 > $AO/${sp}_s2_apply.log 2>&1 || die "$sp 적용 실패"
        echo "$(date) $0 pid $$ GPU$GPU" > "$new/$OWN_MARK"
    fi
    [ -f "$new/$OWN_MARK" ] || die "$new 표식 없음"
    if [ ! -f $new/.epdms_done ]; then
        if [ $sp = navtest ]; then
            ( source $NAVSIM_ENV_SH && bash tools/navsim/run_navsim_eval_cpu8.sh $new/navsim_pred.pkl $new/epdms $INFOS ) > $AO/${sp}_s2_score.log 2>&1 7>&-
        else
            bash scripts/navsim/run_navhard_eval_cpu8.sh $new/navsim_pred.pkl $new/epdms $NH_INFOS > $AO/${sp}_s2_score.log 2>&1 7>&-
        fi || die "$sp 채점 실패($AO/${sp}_s2_score.log)"
        touch $new/.epdms_done
    fi
    log "완료: $sp s2 + 안전 필터 → $new/epdms"
}
apply_one navtest
apply_one navhard

# ---------------------------------------------------------------- 5) 3 시드 평균
CUDA_VISIBLE_DEVICES="" $PY $SS/seed_mean_3seed_20261118.py --eval-root $EVD --seeds 0 1 2 --out-prefix $MO/three_seed_mean | tee -a "$LOGF" \
    || die "3 시드 평균 실패"
log "=== 완료: $MO/three_seed_mean.{json,md} ==="
echo "SEED2_CHAIN_DONE" >> "$LOGF"
