#!/bin/bash
# 수정(2026-11-12): B2D MCMC SFT 체인(기동하지 않음; 기동은 사용자 승인 + 독립 검토 2회 뒤) — 새 파일.
#   이름이 run_mcmc_sft_ 로 시작하지 않는다(B2D·NAVSIM 학생 체인의 GPU1 대기 pgrep '^bash [^ ]*run_mcmc_sft_' 에 걸리지 않게).
#   results/.mcmc_sft_chain.lock(nuScenes 체인 잠금)은 건드리지 않는다 — 이 체인 잠금은 results/.b2d_mcmc_sft_chain.lock.
#   설계·근거 docs/b2d_post_s1_prep_20261112.md. 안전 규칙은 scripts/navsim/mcmc_sft_navsim_vz0_b32_20261112.sh 와 같다:
#   실패 = 정지(die), 이 체인 표식(.chain_b2d_mcmc_sft)이 없는 기존 results/·evaluation/ 폴더는 덮어쓰지 않음, GPU 작업 정리는
#   setsid 프로세스 그룹으로만, 학습·덤프에는 HIPAD_DAF_DETERMINISTIC 를 넣지 않고(시작 시 unset) 평가 추론 명령에만 붙인다
#   (+ --cfg-options cudnn_benchmark=False), CHAIN_DRYRUN=1 이면 정적 검사·대기 조건 1회 확인 뒤 끝(폴더·잠금 파일 생성·GPU 사용 없음).
#   GPU 는 2(B2D 전용)만 쓴다.
#   순서:
#     0) 정적 검사: tools/mcmc_sft/check_sft_configs_b2d.py, 2단계 config max_iters 176,064·run 이름, SFT load_from = 2단계 EMA 변환본,
#        정답 경로, 결정적 확장 import, 도구 파일 존재.
#     1) 대기 S2_WAIT:
#        chain_done(기본) = 2단계 EMA 변환본 results/$S2/iter_176064_ema.pth 있음 + 학생 체인 로그($S2_CHAIN_LOG) 마지막 단계 줄이
#                           "=== 완료:" + 학생 체인 잠금(results/.${S2}_chain.lock) 풀림 → 학생 체인의 1·2단계 개방루프 평가가 모두 끝난 뒤.
#                           로그 마지막 단계 줄이 "[중단]" 이면 정지.
#        ema_ready        = iter_176064.pth·ema_iter_176064.pth 있음 + 로그에 "TRAIN DONE results/$S2" + "[ema_to_ckpt] results/$S2/iter_176064_ema.pth:"
#                           변환 완료 줄 + 60초 크기 불변. (학생 체인이 그 뒤 GPU2 에서 1·2단계 평가를 하는 동안 덤프가 시작될 수 있다 —
#                           각자 GPU2 비어 있음을 확인하고 시작하므로 대개 순차지만 동시에 시작하면 같은 GPU 를 나눠 쓴다(메모리는 충분, 느려질 뿐).)
#        둘 다 CPU 로 열어 state_dict·meta.ema(갱신 횟수 > 0, 출처 ema_iter_176064.pth) 확인 → 엄격 적재(check_load.py, TEST_CFG).
#     2) 덤프(GPU2): tools/mcmc_sft/dump_plan_modes_b2d.py — train 234,769 프레임, 샤드 재개. 재시도는 시그널 종료·명시적 일시 오류만.
#     3) 정답 생성(CPU $GEN_WORKERS 워커): tools/mcmc_sft/gen_mcmc_targets_b2d.py → $TARGET_DIR(targets_{gt,mcmc,randc}.npz).
#     4) 학습(GPU2, 순차): RUNS = "군:학습 시드" 목록(기본 "mcmc:0" — GRPO 시작점). 각 35,212 micro-iter → EMA 변환 →
#        (EVAL_SFT=1, 기본) val 개방루프 결정적 추론(기록용; 보고 수치 아님 — 사용자 규칙 "최종 단계 수치만 보고") → plan_b2d.json.
#   사용: setsid nohup bash scripts/b2d/mcmc_sft_b2d_20261112.sh > results/cloud_gpu2_b2d_mcmc_sft.log 2>&1 < /dev/null &
#         CHAIN_DRYRUN=1 bash scripts/b2d/mcmc_sft_b2d_20261112.sh   (건식 실행)
source /home1/irteam/data-vol1/hipad_env.sh || { echo "hipad_env.sh source 실패"; exit 1; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=2
export OMP_NUM_THREADS=8
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
set -e
unset HIPAD_DAF_DETERMINISTIC
GPU=2
DRY=${CHAIN_DRYRUN:-0}
S2_WAIT=${S2_WAIT:-chain_done}
RUNS=${RUNS:-"mcmc:0"}
EVAL_SFT=${EVAL_SFT:-1}
GEN_WORKERS=${GEN_WORKERS:-16}
DUMP_WORKERS=${DUMP_WORKERS:-8}
EVAL_EXTRA=(cudnn_benchmark=False)
C=configs/b2d/v2_teacher/stage2
SC=$C/mcmc_sft
S2=hipad_b2d_laq_v2_teacher_stage2_e3_nuim
S2_CFG=$C/train_e3_nuim.py
TEST_CFG=$C/test_e3_nuim.py
S2_CHAIN_LOG=${S2_CHAIN_LOG:-results/cloud_gpu2_b2d_v2_teacher_e3_nuim.log}
S2_LOCK=results/.${S2}_chain.lock
STAGE3=hipad_b2d_laq_v2_teacher_stage3
M2=176064
MAXIT=35212
N_TRAIN=234769
BASE_CK=results/$S2/iter_${M2}_ema.pth
DUMP_DIR=results/mcmc_sft_b2d/dump_train_s2e3nuim_ema
TARGET_DIR=results/mcmc_sft_b2d/s2e3nuim_ema_v1
OWN_MARK=.chain_b2d_mcmc_sft
declare -A CFG=([mcmc]=sft_mcmc [base]=sft_base [randc]=sft_randc)

case "$DRY" in 0|1) ;; *) die "CHAIN_DRYRUN=$DRY" ;; esac
case "$S2_WAIT" in chain_done|ema_ready) ;; *) die "S2_WAIT=$S2_WAIT (chain_done | ema_ready)" ;; esac
case "$EVAL_SFT" in 0|1) ;; *) die "EVAL_SFT=$EVAL_SFT" ;; esac
if [ "$DRY" = 0 ]; then exec 7>"results/.b2d_mcmc_sft_chain.lock"; flock -n 7 || die "이 스크립트가 이미 실행 중"; fi
check_gpu 0
ARMS_IN_RUNS=""
for r in $RUNS; do
    arm=${r%%:*}; sd=${r##*:}
    [ "$arm" != "$r" ] && [ -n "${CFG[$arm]:-}" ] || die "RUNS 의 '$r' — 군:시드(군 = mcmc|base|randc)"
    case "$sd" in ''|*[!0-9]*) die "RUNS 의 '$r' — 시드는 0 이상 정수" ;; esac
    ARMS_IN_RUNS="$ARMS_IN_RUNS $arm"
done
[ "$(printf '%s\n' $RUNS | sort | uniq -d)" = "" ] || die "RUNS 에 같은 군:시드 중복"

cfg_val() {
    $PY - "$1" "$2" <<'PYEOF'
import sys
from mmcv import Config
c = Config.fromfile(sys.argv[1], import_custom_modules=False)
print(eval(sys.argv[2]))
PYEOF
}

wait_until() {
    local name=$1 iv=$2; shift 2
    while : ; do
        if "$@"; then log "[대기 통과] $name"; return 0; fi
        if [ "$DRY" = 1 ]; then log "[DRYRUN] $name: 아직 준비 안 됨(실제 실행이면 ${iv}초 간격으로 대기)"; return 0; fi
        log "$name 대기 → ${iv}초 뒤 다시 확인"; sleep "$iv"
    done
}

gpu_idle() {
    local a
    a=$(nvidia-smi -i "$1" --query-compute-apps=pid --format=csv,noheader) || die "nvidia-smi 실패(GPU$1)"
    [ -z "$a" ] && return 0
    log "  GPU$1 사용 중(PID $(echo $a | tr '\n' ' '))"; return 1
}
wait_gpu_free() { wait_until "GPU$GPU 비어 있음" 600 gpu_idle $GPU; }

strict_check() { CUDA_VISIBLE_DEVICES="" PYTHONPATH=. $PY tools/navsim/grpo/check_load.py --config "$1" --ckpt "$2" || die "엄격 적재 실패: $1 ← $2"; }

ck_opens() {
    CUDA_VISIBLE_DEVICES="" $PY - "$BASE_CK" "$M2" <<'PYEOF' || { log "  $BASE_CK 를 열 수 없다(쓰는 중이거나 손상)"; return 1; }
import sys, torch
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)   # 저장소 자체 체크포인트
sd = ck.get("state_dict", ck)
assert len(sd) > 100, len(sd)
ema = ck["meta"]["ema"]
assert ema["n_updates"] > 0 and ema["source"].endswith(f"ema_iter_{sys.argv[2]}.pth"), ema
PYEOF
}

size_stable() {
    local a b
    a=$(stat -c %s "$1" 2>/dev/null) || return 1
    [ "$DRY" = 1 ] && return 0
    sleep 60; b=$(stat -c %s "$1" 2>/dev/null) || return 1
    [ "$a" = "$b" ] || { log "  $1 크기 변하는 중($a → $b)"; return 1; }
}

last_stage_line() { grep -E "^\[[^]]+\] (===|\[중단\])" "$S2_CHAIN_LOG" 2>/dev/null | tail -1 || true; }

s2_ema_ready() {
    # 수정(2026-11-12): 검토 B — 중단 판정을 파일 확인보다 먼저(체인이 EMA 변환 전에 죽으면 끝없이 기다리던 결함),
    #   잠금이 풀렸는데 마지막 단계 줄이 완료·중단 어느 것도 아니면(시그널·OOM 종료) 정지.
    #   #이전: [ -f "$BASE_CK" ] 확인이 맨 앞 → 중단 줄을 보지 못함
    local last; last=$(last_stage_line)
    case "$last" in *"[중단]"*) die "학생 체인이 중단돼 있다: $last — 원인 확인 후 다시 실행" ;; esac
    if [ -e "$S2_LOCK" ] && ( exec 9<"$S2_LOCK"; flock -n 9 ) && [[ "$last" != *"=== 완료:"* ]] && [ -n "$last" ]; then
        die "학생 체인 잠금이 풀렸는데 마지막 단계 줄이 완료가 아니다(시그널·OOM 종료 추정): $last"
    fi
    [ -f "$BASE_CK" ] || { log "  2단계 EMA 변환본 없음: $BASE_CK"; return 1; }
    if [ "$S2_WAIT" = chain_done ]; then
        case "$last" in
            *"=== 완료:"*) ;;
            *) log "  학생 체인 미완료(마지막 단계 줄: ${last:-없음})"; return 1 ;;
        esac
        if [ -e "$S2_LOCK" ] && ! ( exec 9<"$S2_LOCK"; flock -n 9 ); then log "  $S2_LOCK 잠김(학생 체인 실행 중)"; return 1; fi
    else
        [ -f "results/$S2/iter_$M2.pth" ] && [ -f "results/$S2/ema_iter_$M2.pth" ] || { log "  2단계 체크포인트 없음"; return 1; }
        grep -qE "TRAIN DONE results/${S2}\$" "$S2_CHAIN_LOG" 2>/dev/null || { log "  'TRAIN DONE results/$S2' 줄 없음"; return 1; }
        grep -qF "[ema_to_ckpt] $BASE_CK:" "$S2_CHAIN_LOG" 2>/dev/null || { log "  변환 완료 줄 없음"; return 1; }
        size_stable "$BASE_CK" || return 1
    fi
    ck_opens
}

claim_dir() {
    local d=$1
    if [ -e "$d" ] && [ ! -f "$d/$OWN_MARK" ]; then die "$d 가 이미 있고 이 체인이 만든 폴더가 아니다(표식 $OWN_MARK 없음) — 덮어쓰지 않음"; fi
    [ "$DRY" = 1 ] && return 0
    mkdir -p "$d"; [ -f "$d/$OWN_MARK" ] || echo "$(date) $0 pid $$" > "$d/$OWN_MARK"
}

run_gpu_job() {
    local lg=$1; shift
    local TP rc=0
    setsid "$@" > "$lg" 2>&1 < /dev/null 7>&- &
    TP=$!; wait $TP || rc=$?
    kill -TERM -- -$TP 2>/dev/null || true; sleep 10; kill -KILL -- -$TP 2>/dev/null || true
    return $rc
}

dump_stage() {
    claim_dir "$DUMP_DIR"
    if [ -f "$DUMP_DIR/.dump_done" ]; then log "덤프 이미 완료 — 넘어감"; return 0; fi
    local try=0 lg drc
    while : ; do
        wait_gpu_free
        lg="$DUMP_DIR/dump_try${try}_$(date +%m%d_%H%M%S).log"
        log "DUMP(GPU$GPU) $TEST_CFG $BASE_CK → $DUMP_DIR (try $try/$MAX_RETRY)"
        drc=0
        run_gpu_job "$lg" env CUDA_VISIBLE_DEVICES=$GPU $PY tools/mcmc_sft/dump_plan_modes_b2d.py "$TEST_CFG" "$BASE_CK" \
            --split train --out "$DUMP_DIR" --workers "$DUMP_WORKERS" --runs_per_shard 200 || drc=$?
        [ "$drc" = 0 ] && break
        if [ "$drc" -lt 128 ] && ! tail -n 60 "$lg" | grep -qE "Input/output error|Errno 5\b|Stale file handle|Errno 116|DataLoader worker \(pid [0-9]+\) is killed"; then
            die "덤프 실패 rc=$drc — 시그널·일시 오류가 아니라 결정적 실패로 보고 정지($lg)"
        fi
        try=$((try + 1)); [ $try -gt "$MAX_RETRY" ] && die "덤프 재시도 초과($lg)"
        log "덤프 비정상 종료 rc=$drc(시그널·일시 오류) → 60초 뒤 샤드 재개"; sleep 60
    done
    grep -q "^\[완료\]" "$lg" || die "덤프 완료 줄 없음($lg)"
    touch "$DUMP_DIR/.dump_done"
}

gen_stage() {
    claim_dir "$TARGET_DIR"
    if [ -f "$TARGET_DIR/.gen_done" ]; then log "정답 생성 이미 완료 — 넘어감"; return 0; fi
    log "정답 생성(CPU $GEN_WORKERS 워커) $DUMP_DIR → $TARGET_DIR"
    CUDA_VISIBLE_DEVICES="" PYTHONPATH=. $PY tools/mcmc_sft/gen_mcmc_targets_b2d.py --dump "$DUMP_DIR" --out "$TARGET_DIR" \
        --workers "$GEN_WORKERS" > "$TARGET_DIR/gen_$(date +%m%d_%H%M%S).log" 2>&1 || die "정답 생성 실패($TARGET_DIR/gen_*.log)"
    $PY - "$TARGET_DIR" "$N_TRAIN" <<'PYEOF' || die "정답 파일 검사 실패"
import sys, json, numpy as np
d, n = sys.argv[1], int(sys.argv[2])
for a in ("gt", "mcmc", "randc"):
    z = np.load(f"{d}/targets_{a}.npz")
    assert not bool(z["smoke"]) and len(z["token"]) == n and z["gt_ego_plan_sft_2hz"].shape == (n, 6, 2), a
st = json.load(open(f"{d}/stats.json"))
assert not st["smoke"] and st["n_run"] == st["n_valid"], st
print("정답 파일 확인:", {a: round(st[a]["accept_rate"], 3) for a in ("mcmc", "randc")}, st["C_modes"])
PYEOF
    touch "$TARGET_DIR/.gen_done"
}

infer_one() {  # $1 ckpt, $2 출력 폴더 — 결정적 추론(기록용)
    local ck=$1 out=$2
    claim_dir "$out"
    if [ ! -f "$out/.infer_done" ]; then
        strict_check "$TEST_CFG" "$ck"
        wait_gpu_free
        HIPAD_DAF_DETERMINISTIC=1 run_eval "$TEST_CFG" "$ck" "$out" "${EVAL_EXTRA[@]}" || die "$out 추론 실패"
        [ -f "$out/results.pkl" ] || die "$out/results.pkl 이 없다"
        touch "$out/.infer_done"
    fi
    PYTHONPATH=. $PY tools/b2d/summarize_openloop_plan.py "$out/results.pkl" --out "$out/plan_b2d.json" > /dev/null || die "$out 요약 실패"
}

train_arm() {  # $1 군, $2 학습 시드
    local arm=$1 seed=$2 cfg=$SC/${CFG[$1]}.py name=${STAGE3}_${CFG[$1]}_s$2 wd
    wd=results/$name
    [ -f "$cfg" ] || die "config 없음: $cfg"
    claim_dir "$wd"
    log "=== 군 $arm(${CFG[$arm]}) 시드 $seed → $wd ==="
    if [ -f "$wd/iter_$MAXIT.pth" ] && [ -f "$wd/ema_iter_$MAXIT.pth" ]; then log "학습 이미 완료 — 넘어감"; else
        wait_gpu_free
        run_train "$cfg" "$wd" --seed "$seed" || die "학습 실패: $wd"
        [ -f "$wd/iter_$MAXIT.pth" ] && [ -f "$wd/ema_iter_$MAXIT.pth" ] || die "$wd: iter_$MAXIT.pth / ema_iter_$MAXIT.pth 없음"
    fi
    [ -f "$wd/iter_${MAXIT}_ema.pth" ] || CUDA_VISIBLE_DEVICES="" $PY tools/ema_to_ckpt.py "$wd" $MAXIT --config "$cfg" || die "$arm EMA 변환 실패"
    [ -f "$wd/iter_${MAXIT}_ema.pth" ] || die "$wd/iter_${MAXIT}_ema.pth 없음"
    [ "$EVAL_SFT" = 1 ] && infer_one "$wd/iter_${MAXIT}_ema.pth" "evaluation/${name}_ema_det"
    log "군 $arm 시드 $seed 완료: $wd/iter_${MAXIT}_ema.pth"
}

# ---------------------------------------------------------------- 0) 정적 검사
log "=== B2D MCMC SFT 체인 시작 (GPU$GPU, RUNS=\"$RUNS\", S2_WAIT=$S2_WAIT, EVAL_SFT=$EVAL_SFT, DRYRUN=$DRY) ==="
# 수정(2026-11-12): 검토 B — pipefail 없이 | tail 이면 검사 실패가 무시됨 → 출력 저장 뒤 rc 확인 #이전 ... configs | tail -1 || die
_chk=$(PYTHONPATH=. $PY tools/mcmc_sft/check_sft_configs_b2d.py configs 2>&1) || die "SFT config 검사 실패: $(echo "$_chk" | tail -3)"
echo "$_chk" | tail -1
[ "$(cfg_val $S2_CFG 'c.runner.max_iters')" = "$M2" ] || die "2단계 config max_iters != $M2"
[ "$(cfg_val $S2_CFG 'c.run_name')" = "$S2" ] || die "2단계 config run_name != $S2"
for f in $TEST_CFG tools/mcmc_sft/dump_plan_modes_b2d.py tools/mcmc_sft/gen_mcmc_targets_b2d.py tools/b2d_mcmc_sft_register.py \
         tools/b2d/summarize_openloop_plan.py tools/navsim/grpo/check_load.py tools/ema_to_ckpt.py; do [ -f "$f" ] || die "없음: $f"; done
HIPAD_DAF_DETERMINISTIC=1 CUDA_VISIBLE_DEVICES="" PYTHONPATH=. $PY - <<'PYEOF' > /dev/null 2>&1 || die "결정적 커널 스위치 확인 실패(mmdet3d_plugin/ops/daf_det)"
import os, sys
from mmdet3d_plugin.ops import deformable_aggregation as D
assert os.environ.get("HIPAD_DAF_DETERMINISTIC") == "1"
D._daf_det_forward()
assert any("daf_det" in m for m in sys.modules)
PYEOF
log "결정적 커널 확장 import 확인, 평가 추론 추가 옵션: HIPAD_DAF_DETERMINISTIC=1 --cfg-options ${EVAL_EXTRA[*]}"
for r in $(printf '%s\n' $ARMS_IN_RUNS | sort -u); do
    lf=$(cfg_val $SC/${CFG[$r]}.py "c.load_from") || die "config 읽기 실패: ${CFG[$r]}"
    [ "${lf#./}" = "$BASE_CK" ] || die "${CFG[$r]}.py load_from($lf) != $BASE_CK"
    [ "$(cfg_val $SC/${CFG[$r]}.py 'c.runner.max_iters')" = "$MAXIT" ] || die "${CFG[$r]}.py max_iters != $MAXIT"
    if [ "$r" != base ]; then
        tf=$(cfg_val $SC/${CFG[$r]}.py "c.data.train.plan_sft_target_file")
        [ "$tf" = "$TARGET_DIR/targets_$r.npz" ] || die "${CFG[$r]}.py 정답 경로 $tf != $TARGET_DIR/targets_$r.npz"
    fi
done
for r in $RUNS; do
    a_=${r%%:*}; s_=${r##*:}
    for d in results/${STAGE3}_${CFG[$a_]}_s$s_ evaluation/${STAGE3}_${CFG[$a_]}_s${s_}_ema_det; do
        if [ -e "$d" ] && [ ! -f "$d/$OWN_MARK" ]; then die "$d 가 이미 있고 이 체인이 만든 폴더가 아니다 — 덮어쓰지 않음"; fi
    done
done
for d in "$DUMP_DIR" "$TARGET_DIR"; do
    if [ -e "$d" ] && [ ! -f "$d/$OWN_MARK" ]; then die "$d 가 이미 있고 이 체인이 만든 폴더가 아니다 — 덮어쓰지 않음"; fi
done

# ---------------------------------------------------------------- 1) 대기
wait_until "B2D 2단계 EMA $BASE_CK (S2_WAIT=$S2_WAIT)" 1800 s2_ema_ready
wait_until "GPU$GPU 비어 있음" 600 gpu_idle $GPU
if [ "$DRY" = 1 ]; then log "=== DRYRUN 끝: 덤프·생성·학습 없이 종료(폴더·잠금 생성 없음) ==="; exit 0; fi
[ -f "$BASE_CK" ] || die "2단계 EMA 없음: $BASE_CK"
strict_check "$TEST_CFG" "$BASE_CK"

# ---------------------------------------------------------------- 2)–4)
dump_stage
gen_stage
for r in $RUNS; do train_arm "${r%%:*}" "${r##*:}"; done
log "=== 완료: $(for r in $RUNS; do printf "results/${STAGE3}_%s_s%s/iter_${MAXIT}_ema.pth " "${CFG[${r%%:*}]}" "${r##*:}"; done) ==="
