#!/bin/bash
# 수정(2026-11-16): 새 체인(기동하지 않음; 기동은 사용자 승인 + 소스 수정 독립 검토 2회 뒤) — 안전·승차감 가중 보상 GRPO 재학습.
#   설계 docs/grpo_navsim_safe_20261116.md, 바뀐 것 전체 docs/grpo_navsim_safe_20261116.diff.
#   scripts/navsim/grpo_navsim_vz0_b32_20261112.sh(무수정)의 "full" 런 학습·결정적 navtest 평가·navhard 평가 부분만 복사한 것이다. 다른 점:
#   (a) 보상만 다르다: GRPO config = configs/navsim/v2_teacher/grpo_safe_20261116/full_s{0,1}.py
#       (= grpo_vz0_b32/full_s{0,1}.py + reward_weights(ep 5, ttc 10, lk 2, hc 2, ec 5)). steps·M·G·micro_batch·accum·lr·λ_BC·λ_cls·시드·
#       데이터·시작 체크포인트·관문 산출물(κ, σ_ref, G0 커널, B0 기준, μ_ref)은 최종 "full" 런과 같다.
#   (b) 관문(select·gates)은 다시 하지 않는다 — results/grpo_navsim_vz0_b32_20261112/{select,gates} 를 읽기만 한다(쓰지 않음).
#       chain_guard 는 부르지 않는다(gates_check.json 을 다시 쓰므로) — 대신 기존 gates_check.json 의 passed=True·승인 파일·INIT 일치를 읽어 확인.
#   (c) 고정 배정(사용자 지시 11-16): GRPO_GPU=1 → full_s0, GRPO_GPU=3 → full_s1. 두 GPU 병행.
#   (d) 출력: results/grpo_navsim_safe_20261116/runs/<런>, evaluation/grpo_navsim_safe_20261116/<런>(navtest), <런>_navhard.
#       표식 .chain_grpo_navsim_safe_20261116 이 없는 기존 폴더는 덮어쓰지 않는다.
#   (e) 평가는 기존 최종 런과 같다: navtest = tools/test.py(HIPAD_DAF_DETERMINISTIC=1, cudnn_benchmark=False) + tools/navsim/run_navsim_eval_cpu8.sh,
#       navhard = scripts/navsim/run_navhard_infer_det_20261112.sh(2단계 EPDMS). 시작점(b0) 평가는 기존 evaluation/grpo_navsim_vz0_b32_20261112/b0 를 쓴다.
#   (f) 정적 검사: 새 config 가 기존 full config 와 reward_weights 하나만 다름, INIT 엄격 적재(MODEL_CFG·TEST_CFG), CPU 시험(기존 22 개 +
#       test_safe_reward_cfg_20261116.py), 채점 환경. CHAIN_DRYRUN=1 이면 검사·대기 조건 1회 확인만(폴더·잠금·로그 없음).
#   사용(기동은 사용자 승인 뒤):
#     cd /home1/irteam/data-vol1/src/HiP-AD_refactor
#     GRPO_GPU=1 setsid nohup bash scripts/navsim/grpo_navsim_safe_20261116.sh > results/grpo_navsim_safe_20261116_gpu1.log 2>&1 < /dev/null &
#     GRPO_GPU=3 setsid nohup bash scripts/navsim/grpo_navsim_safe_20261116.sh > results/grpo_navsim_safe_20261116_gpu3.log 2>&1 < /dev/null &
#     건식: CHAIN_DRYRUN=1 GRPO_GPU=1 bash scripts/navsim/grpo_navsim_safe_20261116.sh
CHAIN_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
source /home1/irteam/data-vol1/hipad_env.sh || { echo "hipad_env.sh source 실패"; exit 1; }
cd "$CHAIN_ROOT"
source scripts/common.sh
set -e
set -u
unset HIPAD_DAF_DETERMINISTIC                      # 학습에는 결정적 스위치를 넣지 않는다(기존 full 런과 같음). 평가 명령에만 넣는다
export CUDA_DEVICE_ORDER=PCI_BUS_ID
DRY=${CHAIN_DRYRUN:-0}
GPU=${GRPO_GPU:-}
MAX_RETRY=${MAX_RETRY:-2}
EVAL_NAVHARD=${EVAL_NAVHARD:-1}
TAG=safe_20261116
case "$GPU" in
    1) RUN=full_s0; export GRPO_ALLOW_GPU=1 ;;
    3) RUN=full_s1 ;;
    *) echo "GRPO_GPU=$GPU — 1(full_s0) 또는 3(full_s1)만"; exit 1 ;;
esac
C2=configs/navsim/v2_teacher/stage2
MCFG=$C2/mcmc_sft_vz0_b32/sft_mcmc.py
TCFG=$C2/test_e3_nuim_gtfilt_vz0_b32.py
GC=configs/navsim/v2_teacher/grpo_safe_20261116
GC_REF=configs/navsim/v2_teacher/grpo_vz0_b32
OLD=results/grpo_navsim_vz0_b32_20261112
GATES=$OLD/gates
SELJ=$OLD/select/selection.json
APPROVED=results/.grpo_gate_criteria_approved_vz0_b32_20261112
ROOTD=results/grpo_navsim_$TAG
EVD=evaluation/grpo_navsim_$TAG
NAVSIM_ENV_SH=scripts/navsim/navsim_env.sh
INFOS=data/infos/navsim_20261019/navsim_navtest.pkl
NAVHARD_SH=scripts/navsim/run_navhard_infer_det_20261112.sh
EVAL_EXTRA=(cudnn_benchmark=False)
OWN_MARK=.chain_grpo_navsim_$TAG
G=tools/navsim/grpo
export CUDA_VISIBLE_DEVICES=$GPU
export OMP_NUM_THREADS=8
export PYTHONPATH=.
if [ "$DRY" != 1 ]; then
    exec 7>"results/.grpo_navsim_${TAG}_gpu${GPU}.lock"; flock -n 7 || die "GPU$GPU 의 이 체인이 이미 실행 중"
fi

claim_dir() {
    local d=$1
    if [ -e "$d" ] && [ ! -f "$d/$OWN_MARK" ]; then die "$d 가 이미 있고 이 체인이 만든 폴더가 아니다(표식 $OWN_MARK 없음) — 덮어쓰지 않음"; fi
    [ "$DRY" = 1 ] && return 0
    mkdir -p "$d"; [ -f "$d/$OWN_MARK" ] || echo "$(date) $0 pid $$ GPU$GPU" > "$d/$OWN_MARK"
}
run_gpu_job() {  # 기존 체인과 같음: setsid 그룹으로 띄우고 끝나면 그 그룹만 정리
    local lg=$1; shift
    local TP rc=0
    setsid "$@" > "$lg" 2>&1 < /dev/null 5>&- 6>&- 7>&- 8>&- &
    TP=$!; wait $TP || rc=$?
    kill -TERM -- -$TP 2>/dev/null || true; sleep 10; kill -KILL -- -$TP 2>/dev/null || true
    return $rc
}
with_retry() {  # 기존 체인과 같음: 시그널 종료(rc ≥ 128)만 재시도(train_loop 가 latest.pth 에서 재개)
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
jget() { $PY -c "import json,sys;print(json.load(open(sys.argv[1]))[sys.argv[2]])" "$1" "$2"; }
gpu_free() {
    local a
    a=$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader) || die "nvidia-smi 실패(GPU$GPU)"
    [ -z "$a" ] && return 0
    log "  GPU$GPU 사용 중(PID $(echo $a | tr '\n' ' '))"; return 1
}
wait_gpu_free() {
    while : ; do
        if gpu_free; then log "[대기 통과] GPU$GPU 비어 있음"; return 0; fi
        if [ "$DRY" = 1 ]; then log "[DRYRUN] GPU$GPU 사용 중(실제 실행이면 600초 간격 대기)"; return 0; fi
        sleep 600
    done
}
strict_check() {
    CUDA_VISIBLE_DEVICES="" $PY $G/check_load.py --config "$1" --ckpt "$2" > /dev/null || die "엄격 적재 실패: $1 ← $2"
    log "  엄격 적재 통과: $1 ← $2"
}

# ---------------------------------------------------------------- 0) 정적 검사
log "=== GRPO NAVSIM 안전·승차감 가중 보상 체인 GPU$GPU RUN=$RUN DRYRUN=$DRY ==="
for f in "$MCFG" "$TCFG" "$GC/grpo_base.py" "$GC/$RUN.py" "$GC_REF/$RUN.py" "$NAVHARD_SH" "$SELJ" "$APPROVED" \
         "$GATES/g1.json" "$GATES/sigma_ref.json" "$GATES/g0_kernel.json" "$GATES/b0_stats.json" "$GATES/mu_ref.npz" "$GATES/gates_check.json"; do
    [ -e "$f" ] || die "없음: $f"
done
INIT=$(jget "$SELJ" init)
[ -f "$INIT" ] || die "INIT 없음: $INIT"
grep -qx "대상 INIT $INIT" "$APPROVED" || die "승인 파일 $APPROVED 의 INIT 이 $INIT 가 아니다"
[ "$(jget "$GATES/gates_check.json" passed)" = True ] || die "$GATES/gates_check.json passed 아님"
CUDA_VISIBLE_DEVICES="" $PY - "$GC/$RUN.py" "$GC_REF/$RUN.py" <<'PYEOF' || die "config 검사 실패(위 출력)"
import sys
sys.path.insert(0, "tools/navsim/grpo")
import train_loop as TL
new, ref = TL.load_grpo(sys.argv[1], [], False), TL.load_grpo(sys.argv[2], [], False)
diff = {k for k in set(new) | set(ref) if new.get(k) != ref.get(k)}
assert diff == {"reward_weights"}, diff
assert new["reward_weights"] == dict(ep=5.0, ttc=10.0, lk=2.0, hc=2.0, ec=5.0), new["reward_weights"]
assert (new["variant"], new["bc_target"], new["steps"], new["M"], new["G"], new["micro_batch"], new["accum"], new["lr"],
        new["lambda_bc"], new["lambda_cls"]) == ("Full", "sft", 3000, 4, 8, 8, 6, 1e-5, 0.1, 0.5), new
print(f"config 검사 통과: {sys.argv[1]} = {sys.argv[2]} + reward_weights {new['reward_weights']} (시드 {new['seed']})")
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
[ -f "$INFOS" ] || die "navtest info 없음: $INFOS"
if [ "$EVAL_NAVHARD" = 1 ]; then
    for f in data/infos/navsim_navhard_20261105/{navsim_navhard_two_stage,teacher_map_navhard,navsim_ego_input_navhard}.pkl; do [ -f "$f" ] || die "navhard 준비물 없음: $f"; done
fi
for d in "$ROOTD" "$EVD"; do if [ -e "$d" ] && [ ! -f "$d/$OWN_MARK" ]; then die "$d 가 이미 있고 이 체인이 만든 폴더가 아니다"; fi; done
strict_check "$MCFG" "$INIT"; strict_check "$TCFG" "$INIT"
if [ "$DRY" = 1 ]; then
    GRPO_TEST_CKPT="$INIT" GRPO_TEST_CFG="$MCFG" CUDA_VISIBLE_DEVICES="" $PY $G/tests/run_cpu_tests_vz0_b32_20261112.py 2>&1 | tail -n 2
    [ "${PIPESTATUS[0]}" = 0 ] || die "CPU 단위 시험 실패"
    CUDA_VISIBLE_DEVICES="" $PY $G/tests/test_safe_reward_cfg_20261116.py 2>&1 | grep -v -i warn | tail -n 5
    [ "${PIPESTATUS[0]}" = 0 ] || die "보상 가중 config 시험 실패"
    wait_gpu_free
    log "=== DRYRUN 끝: 폴더·잠금 없이 종료 (INIT $INIT) ==="; exit 0
fi
claim_dir "$ROOTD"
if [ ! -f "$ROOTD/.cputest_gpu${GPU}_ok" ]; then
    GRPO_TEST_CKPT="$INIT" GRPO_TEST_CFG="$MCFG" CUDA_VISIBLE_DEVICES="" $PY $G/tests/run_cpu_tests_vz0_b32_20261112.py > "$ROOTD/cputest_gpu$GPU.log" 2>&1 \
        || die "CPU 단위 시험 실패($ROOTD/cputest_gpu$GPU.log)"
    CUDA_VISIBLE_DEVICES="" $PY $G/tests/test_safe_reward_cfg_20261116.py >> "$ROOTD/cputest_gpu$GPU.log" 2>&1 \
        || die "보상 가중 config 시험 실패($ROOTD/cputest_gpu$GPU.log)"
    touch "$ROOTD/.cputest_gpu${GPU}_ok"
fi
log "CPU 시험 통과, INIT = $INIT"

# ---------------------------------------------------------------- 1) 학습
train_one() {
    local wd=$ROOTD/runs/$RUN rc=0
    claim_dir "$ROOTD/runs"; claim_dir "$wd"
    if [ -f "$wd/DONE" ] || [ -f "$wd/G3_STOP.json" ]; then log "$RUN 학습 이미 끝남"; return 0; fi
    wait_gpu_free
    with_retry "학습 $RUN" "$wd/train_gpu$GPU" $PY $G/train_loop.py $GC/$RUN.py --model-config "$MCFG" --init-ckpt "$INIT" --work-dir "$wd" \
        --gates-dir "$GATES" || rc=$?
    [ "$rc" = 3 ] && log "$RUN: G3 중단(기록 — 중단 시점 EMA 를 평가, 표에 'G3 중단' 표시)" || log "$RUN 학습 완료"
    [ -f "$wd/final_ema.pth" ] || die "$wd/final_ema.pth 없음"
}
# ---------------------------------------------------------------- 2) 평가(기존 체인 eval_one 과 같은 절차)
eval_one() {  # $1 체크포인트 $2 출력 $3 navtest|navhard
    local ck=$1 out=$2 kind=$3
    claim_dir "$EVD"; claim_dir "$out"
    exec 8>"$out/.grpo_eval.lock"
    flock -n 8 || die "$out 평가가 다른 체인에서 실행 중(.grpo_eval.lock)"
    if [ ! -f "$out/.load_ok" ]; then
        CUDA_VISIBLE_DEVICES="" $PY $G/check_load.py --config "$TCFG" --ckpt "$ck" > "$out/check_load.log" 2>&1 \
            || die "$ck 가 $TCFG 모델에 엄격 적재되지 않는다($out/check_load.log)"
        touch "$out/.load_ok"
    fi
    if [ "$kind" = navtest ]; then
        if [ ! -f "$out/.infer_done" ]; then
            wait_gpu_free
            HIPAD_DAF_DETERMINISTIC=1 run_eval "$TCFG" "$ck" "$out" "${EVAL_EXTRA[@]}" 5>&- 6>&- 7>&- 8>&- || die "$out 추론 실패"
            [ -f "$out/navsim_pred.pkl" ] || die "$out/navsim_pred.pkl 없음"
            touch "$out/.infer_done"
        fi
        if [ ! -f "$out/.epdms_done" ]; then
            log "EPDMS 채점(워커 8) → $out/epdms"
            ( source $NAVSIM_ENV_SH && bash tools/navsim/run_navsim_eval_cpu8.sh "$out/navsim_pred.pkl" "$out/epdms" "$INFOS" ) 5>&- 6>&- 7>&- 8>&- \
                || die "$out EPDMS 실패"
            touch "$out/.epdms_done"
        fi
    elif [ ! -f "$out/.navhard_done" ]; then   # navhard — 평가 전용(선택·튜닝 금지)
        wait_gpu_free
        CUDA_VISIBLE_DEVICES=$GPU bash $NAVHARD_SH "$TCFG" "$ck" "${out}_navhard" 5>&- 6>&- 7>&- 8>&- || die "${out}_navhard 실패"
        touch "$out/.navhard_done"
    fi
    exec 8>&-
}

train_one
eval_one "$ROOTD/runs/$RUN/final_ema.pth" "$EVD/$RUN" navtest
[ "$EVAL_NAVHARD" = 1 ] && eval_one "$ROOTD/runs/$RUN/final_ema.pth" "$EVD/$RUN" navhard
log "=== 완료 GPU$GPU $RUN: navtest $EVD/$RUN/epdms, navhard ${EVD}/${RUN}_navhard/epdms ==="
