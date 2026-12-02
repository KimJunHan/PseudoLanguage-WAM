#!/bin/bash
# 수정(2026-11-12): B2D GRPO 체인(기동하지 않음; 기동은 사용자 승인 + 독립 검토 2회 뒤) — 새 파일. 설계 docs/b2d_grpo_20261112.md.
#   B2D 최종 경로: 2단계 → MCMC SFT(scripts/b2d/mcmc_sft_b2d_20261112.sh) → GRPO(이 체인). 이름은 run_mcmc_sft_ 로 시작하지 않고,
#   results/.mcmc_sft_chain.lock(nuScenes)·results/.b2d_mcmc_sft_chain.lock(B2D MCMC 체인)은 열지 않고 잠김 여부만 읽는다.
#   안전 규칙(MCMC 체인과 같음): 실패 = 정지(die), 이 체인 표식(.chain_b2d_grpo_20261112)이 없는 기존 폴더는 덮어쓰지 않음,
#   GPU 작업은 setsid 프로세스 그룹으로 띄우고 그 그룹만 정리, 학습·관문에는 HIPAD_DAF_DETERMINISTIC 를 넣지 않음(시작 시 unset;
#   최종 평가는 scripts/b2d/final_eval_det_b2d_20261112.sh 가 추론 명령에만 붙인다). GPU 는 2(B2D 전용)만.
#   CHAIN_DRYRUN=1: 정적 검사·CPU 시험·대기 조건 1회 확인만(폴더·잠금·로그 파일 생성·GPU 사용 없음).
#   순서:
#     0) 정적 검사: GRPO config 로드·bc_target "sft", MODEL_CFG(SFT 디코더·정답 경로), 도구 파일, CPU 단위 시험(보상 7 + 정책·이점 4).
#     1) 대기: MCMC SFT 시드 0 EMA results/$SFT/iter_35212_ema.pth 있음 + 그 폴더의 MCMC 체인 표식 + 60초 크기 불변 + CPU 로 열림(meta.ema)
#        + 정답 targets_mcmc.npz·.gen_done + MCMC 체인 로그의 "군 mcmc 시드 0 완료: <EMA>" 줄 + (EVAL_SFT 기록이 있으면) .infer_done
#        + MCMC 체인 잠금 풀림(마지막 단계 줄 "[중단]" 이면 정지) → 엄격 적재(MODEL_CFG, TEST_CFG).
#     2) 관문(GPU2): (a) train_loop --gate-dump: 장면 해시 % 20 == 0 부분집합(train)에서 서로 다른 RL 프레임 최대 4000 개 →
#        g1.json(κ: 앵커 내 보상 분산 비율 ≥ 0.25 인 가장 작은 κ), b0_stats.json(G3 기준), mu_ref.npz(KL 감시). G1 no-go 면 정지.
#        (b) train_loop --measure-sigma-ref 10(변형 B1, 같은 κ): γ 중앙값 → sigma_ref.json(NAVSIM G2-5 규칙).
#     3) 학습(GPU2): RUNS(기본 full_s0) 마다 train_loop → final_ema.pth·DONE. 종료 코드 3 = G3 중단(G3_STOP.json 기록, 평가는 하되 로그에 표시).
#        시그널 종료(rc ≥ 128)만 재시도(latest.pth 에서 이어함), 그 밖의 실패는 정지.
#     4) 평가: final_ema.pth 를 TEST_CFG 에 엄격 적재 → final_eval_det_b2d_20261112.sh(REPEAT=2, GPU2, 결정적) → plan_b2d.json(보고 수치).
#   사용: setsid nohup bash scripts/b2d/grpo_b2d_20261112.sh > results/cloud_gpu2_b2d_grpo_20261112.log 2>&1 < /dev/null &
#         CHAIN_DRYRUN=1 bash scripts/b2d/grpo_b2d_20261112.sh
CHAIN_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
source /home1/irteam/data-vol1/hipad_env.sh || { echo "hipad_env.sh source 실패"; exit 1; }
cd "$CHAIN_ROOT"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=2
export OMP_NUM_THREADS=8
source scripts/common.sh
set -e
set -u
unset HIPAD_DAF_DETERMINISTIC
GPU=2
DRY=${CHAIN_DRYRUN:-0}
RUNS=${RUNS:-full_s0}
MAX_RETRY=${MAX_RETRY:-2}
SIGMA_K=10
GATE_SELECT="hash_mod:20:0"
GATE_MAX_FRAMES=4000
TAG=b2d_grpo_20261112
OWN_MARK=.chain_$TAG
C2=configs/b2d/v2_teacher/stage2
MCFG=$C2/mcmc_sft/sft_mcmc.py
TEST_CFG=$C2/test_e3_nuim.py
GC=configs/b2d/v2_teacher/grpo
G=tools/b2d/grpo
STAGE3=hipad_b2d_laq_v2_teacher_stage3
SFT=${STAGE3}_sft_mcmc_s0
MAXIT=35212
INIT=results/$SFT/iter_${MAXIT}_ema.pth
SFT_MARK=.chain_b2d_mcmc_sft
TARGET_DIR=results/mcmc_sft_b2d/s2e3nuim_ema_v1
MCMC_LOG=${MCMC_LOG:-results/cloud_gpu2_b2d_mcmc_sft.log}
MCMC_LOCK=results/.b2d_mcmc_sft_chain.lock
STUDENT_LOCK=results/.hipad_b2d_laq_v2_teacher_stage2_e3_nuim_chain.lock   # 수정(2026-11-12): 검토 B — 학생 체인 잠금
RD=results/$TAG
GATES=$RD/gates

case "$DRY" in 0|1) ;; *) die "CHAIN_DRYRUN=$DRY" ;; esac
for r in $RUNS; do [ -f "$GC/$r.py" ] || die "RUNS 의 $r — $GC/$r.py 없음"; done
if [ "$DRY" = 0 ]; then exec 7>"results/.$TAG.lock"; flock -n 7 || die "이 체인이 이미 실행 중(results/.$TAG.lock)"; fi
check_gpu 0

wait_until() {
    local name=$1 iv=$2; shift 2
    while : ; do
        if "$@"; then log "[대기 통과] $name"; return 0; fi
        if [ "$DRY" = 1 ]; then log "[DRYRUN] $name: 아직 준비 안 됨(실제 실행이면 ${iv}초 간격으로 대기)"; return 1; fi
        log "$name 대기 → ${iv}초 뒤 다시 확인"; sleep "$iv"
    done
}
gpu_idle() {
    local a
    a=$(nvidia-smi -i "$1" --query-compute-apps=pid --format=csv,noheader) || die "nvidia-smi 실패(GPU$1)"
    [ -z "$a" ] && return 0
    log "  GPU$1 사용 중(PID $(echo $a | tr '\n' ' '))"; return 1
}
claim_dir() {
    local d=$1
    if [ -e "$d" ] && [ ! -f "$d/$OWN_MARK" ]; then die "$d 가 이미 있고 이 체인이 만든 폴더가 아니다(표식 $OWN_MARK 없음) — 덮어쓰지 않음"; fi
    [ "$DRY" = 1 ] && return 0
    mkdir -p "$d"; [ -f "$d/$OWN_MARK" ] || echo "$(date) $0 pid $$" > "$d/$OWN_MARK"
}
run_gpu_job() {  # $1 로그, 나머지 = 명령. setsid 프로세스 그룹으로 띄우고 끝나면 그 그룹만 정리. 반환 = rc
    local lg=$1; shift
    local TP rc=0
    setsid "$@" > "$lg" 2>&1 < /dev/null 7>&- &
    TP=$!; wait $TP || rc=$?
    kill -TERM -- -$TP 2>/dev/null || true; sleep 10; kill -KILL -- -$TP 2>/dev/null || true
    return $rc
}
with_retry() {  # $1 이름, $2 로그 접두, 나머지 명령. 시그널 종료(rc ≥ 128)만 재시도, 3 = G3 중단은 그대로 돌려줌
    local name=$1 pre=$2; shift 2
    local try=0 rc lg
    while : ; do
        until gpu_idle $GPU; do log "GPU$GPU 사용 중 — 10분 뒤 재확인"; sleep 600; done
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
strict_check() { CUDA_VISIBLE_DEVICES="" PYTHONPATH=. $PY tools/navsim/grpo/check_load.py --config "$1" --ckpt "$2" || die "엄격 적재 실패: $1 ← $2"; }
TL=(env PYTHONPATH=. CUDA_VISIBLE_DEVICES=$GPU $PY $G/train_loop.py)

# ---------------------------------------------------------------- 0) 정적 검사
log "=== B2D GRPO 체인 시작 (GPU$GPU, RUNS=\"$RUNS\", INIT=$INIT, DRYRUN=$DRY) ==="
for f in $MCFG $TEST_CFG $GC/grpo_base.py $G/train_loop.py $G/b2d_reward.py $G/b2d_policy.py $G/b2d_advantage.py $G/b2d_rollout.py \
         $G/tests/test_reward_cpu.py $G/tests/test_policy_adv_cpu.py tools/navsim/grpo/ar1.py tools/navsim/grpo/rollout.py \
         tools/navsim/grpo/check_load.py scripts/b2d/final_eval_det_b2d_20261112.sh tools/b2d/summarize_openloop_plan.py; do
    [ -f "$f" ] || die "없음: $f"
done
CUDA_VISIBLE_DEVICES="" PYTHONPATH=. $PY - "$MCFG" "$GC" $RUNS <<'PYEOF' || die "config 정적 검사 실패"
import sys
from mmcv import Config
m = Config.fromfile(sys.argv[1], import_custom_modules=False)
dh = m.model.head.onedecoder_head
assert dh.type == "SparseOneDecoderB2DSFT" and dh.get("plan_sft_key_multi"), dh.type
assert m.data.train.plan_sft_target_file == "results/mcmc_sft_b2d/s2e3nuim_ema_v1/targets_mcmc.npz", m.data.train.plan_sft_target_file
assert m.data.train.ann_file.endswith("_train.pkl"), m.data.train.ann_file
for r in sys.argv[3:]:
    g = Config.fromfile(f"{sys.argv[2]}/{r}.py").grpo
    assert g.bc_target == "sft" and g.accum == 4 and g.micro_batch == 8, (r, g)
    print(r, dict(g))
PYEOF
log "CPU 단위 시험"
CUDA_VISIBLE_DEVICES="" PYTHONPATH=. $PY $G/tests/test_reward_cpu.py || die "보상 CPU 시험 실패"
CUDA_VISIBLE_DEVICES="" PYTHONPATH=. $PY $G/tests/test_policy_adv_cpu.py || die "정책·이점 CPU 시험 실패"
for d in $RD $GATES; do claim_dir "$d"; done
for r in $RUNS; do
    claim_dir "$RD/runs/$r"
    # 평가 폴더는 final_eval_det_b2d_20261112.sh 가 자기 표식(.b2d_final_eval_det)으로 만든다 — 여기서는 남의 폴더인지만 본다
    for d in "evaluation/${TAG}_${r}_ema_det" "evaluation/${TAG}_${r}_ema_det_repeat"; do
        if [ -e "$d" ] && [ ! -f "$d/.b2d_final_eval_det" ]; then die "$d 가 이미 있고 평가 스크립트가 만든 폴더가 아니다 — 덮어쓰지 않음"; fi
    done
done

# ---------------------------------------------------------------- 1) 대기
last_stage_line() { grep -E "^\[[^]]+\] (===|\[중단\])" "$MCMC_LOG" 2>/dev/null | tail -1 || true; }
init_ready() {
    local last; last=$(last_stage_line)
    case "$last" in *"[중단]"*) die "MCMC SFT 체인이 중단돼 있다: $last — 원인 확인 후 다시 실행" ;; esac
    # 수정(2026-11-12): 검토 B — MCMC 체인이 시그널·OOM 으로 죽으면 [중단] 줄 없이 잠금만 풀려 영원히 기다렸다. 그 경우 멈춘다.
    if [ -e "$MCMC_LOCK" ] && ( exec 9<"$MCMC_LOCK"; flock -n 9 ) && [ -n "$last" ] \
       && [[ "$last" != *"=== 완료:"* ]] && ! grep -qF "군 mcmc 시드 0 완료: $INIT" "$MCMC_LOG" 2>/dev/null; then
        die "MCMC 체인 잠금이 풀렸는데 시드 0 완료 줄도 완료·중단 줄도 없다(시그널·OOM 종료 추정): $last"
    fi
    # 수정(2026-11-12): 검토 B — MCMC 체인을 S2_WAIT=ema_ready 로 띄운 경우에도 학생 체인(GPU2)이 돌고 있으면 기다린다.
    if [ -e "$STUDENT_LOCK" ] && ! ( exec 9<"$STUDENT_LOCK"; flock -n 9 ); then log "  $STUDENT_LOCK 잠김(학생 체인 실행 중)"; return 1; fi
    [ -f "$INIT" ] || { log "  MCMC SFT 시드 0 EMA 없음: $INIT"; return 1; }
    [ -f "results/$SFT/$SFT_MARK" ] || die "results/$SFT 에 MCMC 체인 표식($SFT_MARK)이 없다 — 다른 출처의 체크포인트"
    grep -qF "군 mcmc 시드 0 완료: $INIT" "$MCMC_LOG" 2>/dev/null || { log "  MCMC 체인 로그에 시드 0 완료 줄 없음($MCMC_LOG)"; return 1; }
    [ -f "$TARGET_DIR/.gen_done" ] && [ -f "$TARGET_DIR/targets_mcmc.npz" ] || die "정답 $TARGET_DIR/{.gen_done,targets_mcmc.npz} 없음(시드 0 완료 뒤인데)"
    local ev=evaluation/${SFT}_ema_det
    if [ -d "$ev" ] && [ ! -f "$ev/.infer_done" ]; then log "  MCMC 체인 기록 평가 진행 중($ev)"; return 1; fi
    if [ -e "$MCMC_LOCK" ] && ! ( exec 9<"$MCMC_LOCK"; flock -n 9 ); then log "  $MCMC_LOCK 잠김(MCMC 체인 실행 중 — GPU2 를 쓸 수 있다)"; return 1; fi
    local a b
    a=$(stat -c %s "$INIT"); [ "$DRY" = 1 ] || sleep 60; b=$(stat -c %s "$INIT")
    [ "$a" = "$b" ] || { log "  $INIT 크기 변하는 중"; return 1; }
    CUDA_VISIBLE_DEVICES="" $PY - "$INIT" <<'PYEOF' || { log "  $INIT 를 열 수 없다"; return 1; }
import sys, torch
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)   # 저장소 자체 체크포인트(ema_to_ckpt 출력)
assert len(ck["state_dict"]) > 100
ema = ck["meta"]["ema"]
assert ema["n_updates"] > 0 and ema["source"].endswith("ema_iter_35212.pth"), ema
PYEOF
}
if ! wait_until "MCMC SFT 시드 0 EMA $INIT" 1800 init_ready; then
    log "=== DRYRUN 끝: 시작 체크포인트가 아직 없어 관문·학습·평가 단계는 확인만(폴더·잠금 생성 없음) ==="; exit 0
fi
strict_check "$MCFG" "$INIT"
strict_check "$TEST_CFG" "$INIT"
if [ "$DRY" = 1 ]; then log "=== DRYRUN 끝(관문·학습·평가 생략) ==="; exit 0; fi

# ---------------------------------------------------------------- 2) 관문
if [ ! -f "$GATES/DONE" ]; then
    with_retry "관문 덤프(G1·B0·μ_ref)" "$GATES/gate_dump" "${TL[@]}" $GC/full_s0.py --model-config $MCFG --init-ckpt "$INIT" \
        --work-dir "$GATES/dump_wd" --gate-dump "$GATES" --scene-select "$GATE_SELECT" --gate-max-frames $GATE_MAX_FRAMES --no-resume \
        || die "관문 덤프 실패"   # 수정(2026-11-12): 검토 B — 조용한 종료 방지
    [ -f "$GATES/DONE" ] || die "관문 덤프 DONE 없음"
fi
$PY - "$GATES/g1.json" <<'PYEOF' || die "G1 no-go — κ 후보 모두 앵커 내 보상 분산 비율 < 0.25($GATES/g1.json). 학습하지 않음"
import json, sys
j = json.load(open(sys.argv[1])); print(j); assert j["decision"] == "go"
PYEOF
KAPPA=$($PY -c "import json;print(json.load(open('$GATES/g1.json'))['kappa'])") || die "g1.json 에서 κ 읽기 실패"   # 수정(2026-11-12): 검토 B
if [ ! -f "$GATES/sigma_ref.json" ]; then
    with_retry "σ_ref 측정(B1, κ $KAPPA, $SIGMA_K step)" "$GATES/sigma" "${TL[@]}" $GC/b1_s0.py --model-config $MCFG --init-ckpt "$INIT" \
        --work-dir "$GATES/sigma_wd" --gates-dir "$GATES" --kappa "$KAPPA" --measure-sigma-ref $SIGMA_K --no-resume \
        || die "σ_ref 측정 실패"   # 수정(2026-11-12): 검토 B
    { cp "$GATES/sigma_wd/sigma_ref.json" "$GATES/sigma_ref.json.tmp" && mv "$GATES/sigma_ref.json.tmp" "$GATES/sigma_ref.json"; } || die "sigma_ref.json 복사 실패"
fi
log "관문: κ $KAPPA, σ_ref $($PY -c "import json;print(json.load(open('$GATES/sigma_ref.json'))['sigma_ref'])")"

# ---------------------------------------------------------------- 3) 학습 → 4) 평가
for r in $RUNS; do
    wd=$RD/runs/$r
    rc=0
    if [ -f "$wd/DONE" ] || [ -f "$wd/G3_STOP.json" ]; then log "$r 학습 이미 끝 — 넘어감"; else
        with_retry "GRPO $r" "$wd/train" "${TL[@]}" $GC/$r.py --model-config $MCFG --init-ckpt "$INIT" --work-dir "$wd" --gates-dir "$GATES" || rc=$?
    fi
    [ -f "$wd/G3_STOP.json" ] && log "[G3 중단 기록] $r: $(cat "$wd/G3_STOP.json" | tr '\n' ' ')"
    [ -f "$wd/final_ema.pth" ] || die "$wd/final_ema.pth 없음(rc=$rc)"
    strict_check "$TEST_CFG" "$wd/final_ema.pth"
    out=evaluation/${TAG}_${r}_ema_det
    if [ ! -f "$out/plan_b2d.json" ] || [ ! -f "${out}_repeat/plan_b2d.json" ]; then
        log "결정적 평가 $r → $out (REPEAT=2)"
        CKPT="$wd/final_ema.pth" OUT="$out" REPEAT=2 GPU=$GPU TEST_CFG=$TEST_CFG run_gpu_job "$RD/eval_${r}_$(date +%m%d_%H%M%S).log" \
            bash scripts/b2d/final_eval_det_b2d_20261112.sh || die "$r 평가 실패"
    fi
    log "$r 완료: $out/plan_b2d.json"
done
log "=== 완료: $(for r in $RUNS; do printf "evaluation/${TAG}_%s_ema_det/plan_b2d.json " "$r"; done) ==="
