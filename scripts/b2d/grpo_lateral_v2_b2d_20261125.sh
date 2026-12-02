#!/bin/bash
# 수정(2026-11-25): B2D GRPO 횡 항 v2 체인(학습 → 결정적 개방루프 평가 → 횡 지표·합격 판정 + 선택 손해 분해) — 새 파일.
#   11-24 체인 scripts/b2d/grpo_lateral_b2d_20261124.sh(무수정)의 사본에서 다음만 바꿨다. 설계 docs/b2d_grpo_lateral_v2_20261125.md.
#   - 학습 루프 tools/b2d/grpo_lateral_v2/train_loop_lateral_v2.py, 설정 configs/b2d/v2_teacher/grpo_lateral_v2/ (11-24 대비 sel_spat_lat=True 하나).
#   - 태그 b2d_grpo_lateral_v2_20261125, 기본 GPU=1(B2D_LAT_ALLOW_GPU1=1 필요 — 사용자 승인 2026-11-25).
#   - CPU 시험에 v2 시험 8 개 추가, 건식 실행 = dryrun_lateral_v2.py.
#   - 판정은 같은 도구·같은 9 검사·같은 기준값(SFT, 11-12 GRPO). 보고 전용으로 11-24 런 지표와 선택 손해 분해(diag_spat_drift.py)를 더 남긴다.
#   그 밖(시작 체크포인트, grpo 값, κ·B0·μ_ref 기존 관문 사본, σ_ref 재측정 규칙과 4 배 가드, 평가 명령, 안전 규칙)은 11-24 와 같다.
#   사용: B2D_LAT_ALLOW_GPU1=1 GPU=1 setsid nohup bash scripts/b2d/grpo_lateral_v2_b2d_20261125.sh >> results/cloud_gpu1_b2d_grpo_lateral_v2_20261125.log 2>&1 < /dev/null &
#         CHAIN_DRYRUN=1 B2D_LAT_ALLOW_GPU1=1 GPU=1 bash scripts/b2d/grpo_lateral_v2_b2d_20261125.sh
source /home1/irteam/data-vol1/hipad_env.sh || { echo "hipad_env.sh source 실패"; exit 1; }
SELF=$(readlink -f "${BASH_SOURCE[0]}")
CHAIN_ROOT=/home1/irteam/data-vol1/src/HiP-AD_refactor
cd "$CHAIN_ROOT"
GPU=${GPU:-1}
case "$GPU" in
    0) [ "${HIPAD_ALLOW_GPU0:-0}" = 1 ] || { echo "GPU0 은 HIPAD_ALLOW_GPU0=1 일 때만"; exit 1; } ;;
    1) [ "${B2D_LAT_ALLOW_GPU1:-0}" = 1 ] || { echo "GPU1(nuScenes 전용)은 B2D_LAT_ALLOW_GPU1=1 로 명시할 때만"; exit 1; } ;;
    *) echo "GPU=$GPU — 이 체인은 0 또는 1"; exit 1 ;;
esac
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=$GPU
export OMP_NUM_THREADS=8
source scripts/common.sh
set -e
set -u
unset HIPAD_DAF_DETERMINISTIC
TAG=b2d_grpo_lateral_v2_20261125
OWN_MARK=.chain_$TAG
RD=results/$TAG
GATES=$RD/gates
OLD_GATES=results/b2d_grpo_20261112/gates
C2=configs/b2d/v2_teacher/stage2
MCFG=$C2/mcmc_sft/sft_mcmc.py
TEST_CFG=$C2/test_e3_nuim.py
GC=configs/b2d/v2_teacher/grpo_lateral_v2
GC1=configs/b2d/v2_teacher/grpo_lateral
G=tools/b2d/grpo
GL=tools/b2d/grpo_lateral
GL2=tools/b2d/grpo_lateral_v2
EV_LAT1=evaluation/b2d_grpo_lateral_20261124_full_s0_ema_det
INIT=results/hipad_b2d_laq_v2_teacher_stage3_sft_mcmc_s0/iter_35212_ema.pth
EV_SFT=evaluation/hipad_b2d_laq_v2_teacher_stage3_sft_mcmc_s0_ema_det
EV_GRPO=evaluation/b2d_grpo_20261112_full_s0_ema_det
RUN=full_s0
WD=$RD/runs/$RUN
OUT=evaluation/${TAG}_${RUN}_ema_det
SIGMA_K=10
DRY=${CHAIN_DRYRUN:-0}
SIGMA_MODE=${SIGMA_MODE:-measure}
REPEAT=${REPEAT:-1}
MIN_FREE_GB=${MIN_FREE_GB:-40}
ALLOW_SHARED=${ALLOW_SHARED:-0}
MAX_RETRY=${MAX_RETRY:-2}
strict_check() { CUDA_VISIBLE_DEVICES="" PYTHONPATH=. $PY tools/navsim/grpo/check_load.py --config "$1" --ckpt "$2" || die "엄격 적재 실패: $1 ← $2"; }

# ---------------------------------------------------------------- 평가 하위 모드(run_gpu_job 이 새 bash 로 부른다)
if [ "${1:-}" = "__eval" ]; then
    ck=$2; out=$3
    check_gpu 0
    HIPAD_DAF_DETERMINISTIC=1 CUDA_VISIBLE_DEVICES="" PYTHONPATH=. $PY - <<'PYEOF' > /dev/null 2>&1 || die "결정적 커널 스위치 확인 실패(mmdet3d_plugin/ops/daf_det)"
import os, sys
from mmdet3d_plugin.ops import deformable_aggregation as D
assert os.environ.get("HIPAD_DAF_DETERMINISTIC") == "1"
D._daf_det_forward()
assert any("daf_det" in m for m in sys.modules)
PYEOF
    # scripts/b2d/final_eval_det_b2d_20261112.sh 의 infer_det 와 같은 명령(결정적 커널 + cudnn_benchmark=False, test_e3_nuim.py, --eval bbox)
    HIPAD_DAF_DETERMINISTIC=1 run_eval "$TEST_CFG" "$ck" "$out" cudnn_benchmark=False || die "$out 추론 실패"
    [ -f "$out/results.pkl" ] || die "$out/results.pkl 이 없다"
    touch "$out/.infer_done"
    exit 0
fi

case "$DRY" in 0|1) ;; *) die "CHAIN_DRYRUN=$DRY" ;; esac
case "$SIGMA_MODE" in measure|reuse) ;; *) die "SIGMA_MODE=$SIGMA_MODE (measure|reuse)" ;; esac
case "$REPEAT" in 1|2) ;; *) die "REPEAT=$REPEAT" ;; esac
check_gpu 0

# 실제 실행은 사본으로(실행 중 원본 편집 시 bash 구문 오류 사고 방지)
if [ "$DRY" = 0 ] && [ "${LAT_RUN_COPY:-0}" != 1 ]; then
    mkdir -p "$RD"
    if [ -e "$RD" ] && [ ! -f "$RD/$OWN_MARK" ] && [ -n "$(ls -A "$RD" 2>/dev/null)" ]; then die "$RD 가 이미 있고 이 체인 폴더가 아니다"; fi
    [ -f "$RD/$OWN_MARK" ] || echo "$(date) $SELF pid $$" > "$RD/$OWN_MARK"
    cp_=$RD/launch.run_$(date +%m%d_%H%M%S).sh
    cp "$SELF" "$cp_"
    LAT_RUN_COPY=1 exec bash "$cp_" "$@"
fi

gpu_ready() {
    local a free
    if [ "$ALLOW_SHARED" != 1 ]; then
        a=$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader) || die "nvidia-smi 실패(GPU$GPU)"
        [ -z "$a" ] || { log "  GPU$GPU 사용 중(PID $(echo $a | tr '\n' ' '))"; return 1; }
    fi
    free=$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    [ -n "$free" ] || die "nvidia-smi 여유 메모리 읽기 실패"
    [ "$free" -ge $((MIN_FREE_GB * 1024)) ] || { log "  GPU$GPU 여유 ${free} MiB < ${MIN_FREE_GB} GiB"; return 1; }
    return 0
}
claim_dir() {
    local d=$1
    if [ -e "$d" ] && [ ! -f "$d/$OWN_MARK" ]; then die "$d 가 이미 있고 이 체인이 만든 폴더가 아니다(표식 $OWN_MARK 없음) — 덮어쓰지 않음"; fi
    [ "$DRY" = 1 ] && return 0
    mkdir -p "$d"; [ -f "$d/$OWN_MARK" ] || echo "$(date) $0 pid $$" > "$d/$OWN_MARK"
}
run_gpu_job() {  # $1 로그, 나머지 = 명령. setsid 프로세스 그룹, 끝나면 그 그룹만 정리. 반환 = rc
    local lg=$1; shift
    local TP rc=0
    setsid "$@" > "$lg" 2>&1 < /dev/null 7>&- &
    TP=$!; wait $TP || rc=$?
    kill -TERM -- -$TP 2>/dev/null || true; sleep 10; kill -KILL -- -$TP 2>/dev/null || true
    return $rc
}
with_retry() {  # 기존 체인과 같음: 시그널 종료(rc ≥ 128)만 재시도, 3 = G3 중단은 그대로 돌려줌
    local name=$1 pre=$2; shift 2
    local try=0 rc lg
    while : ; do
        until gpu_ready; do log "GPU$GPU 준비 안 됨 — 10분 뒤 재확인"; sleep 600; done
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
TLL=(env PYTHONPATH=. CUDA_VISIBLE_DEVICES=$GPU HIPAD_ALLOW_GPU0=${HIPAD_ALLOW_GPU0:-0} B2D_LAT_ALLOW_GPU1=${B2D_LAT_ALLOW_GPU1:-0} $PY $GL2/train_loop_lateral_v2.py)

# ---------------------------------------------------------------- 0) 정적 검사·CPU 시험·건식 실행
log "=== B2D GRPO 횡 항 v2 체인 시작 (GPU$GPU, INIT=$INIT, SIGMA_MODE=$SIGMA_MODE, REPEAT=$REPEAT, DRYRUN=$DRY) ==="
for f in $MCFG $TEST_CFG $GC/grpo_base.py $GC/full_s0.py $GC/b1_s0.py $G/train_loop.py $G/b2d_reward.py $G/b2d_policy.py $G/b2d_advantage.py \
         $G/b2d_rollout.py $GL/b2d_reward_lateral.py $GL/train_loop_lateral.py $GL/dryrun_lateral.py $GL/tests/test_lateral_cpu.py \
         $GC1/grpo_base.py $GC1/full_s0.py $GC1/b1_s0.py $GL2/b2d_reward_lateral_v2.py $GL2/train_loop_lateral_v2.py $GL2/dryrun_lateral_v2.py \
         $GL2/tests/test_lateral_v2_cpu.py $GL2/diag_spat_drift.py \
         $G/tests/test_reward_cpu.py $G/tests/test_policy_adv_cpu.py tools/navsim/grpo/check_load.py tools/b2d/summarize_openloop_plan.py \
         tools/b2d/lateral_openloop_b2d.py; do
    [ -f "$f" ] || die "없음: $f"
done
log "CPU 단위 시험"
CUDA_VISIBLE_DEVICES="" PYTHONPATH=. $PY $G/tests/test_reward_cpu.py || die "기존 보상 CPU 시험 실패"
CUDA_VISIBLE_DEVICES="" PYTHONPATH=. $PY $G/tests/test_policy_adv_cpu.py || die "정책·이점 CPU 시험 실패"
CUDA_VISIBLE_DEVICES="" PYTHONPATH=. $PY $GL/tests/test_lateral_cpu.py || die "횡·진행 항 CPU 시험 실패"
CUDA_VISIBLE_DEVICES="" PYTHONPATH=. $PY $GL2/tests/test_lateral_v2_cpu.py || die "v2(선택 목표 spat 횡 계수) CPU 시험 실패"
log "건식 실행 v2(설정 구성 + 실제 v2 작업자·감싸기 + 학습 루프 finish_mb + 지표 도구)"
CUDA_VISIBLE_DEVICES="" PYTHONPATH=. $PY $GL2/dryrun_lateral_v2.py "$MCFG" || die "건식 실행 실패"
if [ "$DRY" = 1 ]; then
    TMPV=$(mktemp -d); trap 'rm -rf "$TMPV"' EXIT
    log "[DRYRUN] val GT 재구성 + SFT 결과 대조(임시 $TMPV)"
    CUDA_VISIBLE_DEVICES="" PYTHONPATH=. $PY tools/b2d/lateral_openloop_b2d.py gt --config "$TEST_CFG" --out "$TMPV/gt_val.npz" || die "GT 재구성 실패"
    CUDA_VISIBLE_DEVICES="" PYTHONPATH=. $PY tools/b2d/lateral_openloop_b2d.py metric "$EV_SFT/results.pkl" --gt "$TMPV/gt_val.npz" --out "$TMPV/lat_sft.json" \
        || die "SFT 지표(GT 대조) 실패"
fi
log "전제 파일"
[ -f "$INIT" ] || die "시작 체크포인트 없음: $INIT"
for f in g1.json b0_stats.json mu_ref.npz sigma_ref.json DONE; do [ -f "$OLD_GATES/$f" ] || die "기존 관문 파일 없음: $OLD_GATES/$f"; done
KAPPA=$($PY - "$OLD_GATES/g1.json" "$OLD_GATES/b0_stats.json" "$INIT" <<'PYEOF'
import json, os, sys
g = json.load(open(sys.argv[1])); b = json.load(open(sys.argv[2]))
assert g["decision"] == "go", g
assert os.path.abspath(b["init_ckpt"]) == os.path.abspath(sys.argv[3]), (b["init_ckpt"], sys.argv[3])   # 같은 시작점의 B0
print(g["kappa"])
PYEOF
) || die "기존 관문 파일 검사 실패"
log "κ $KAPPA (기존 관문, 같은 시작 체크포인트)"
for d in $EV_SFT $EV_GRPO $EV_LAT1; do [ -f "$d/results.pkl" ] && [ -f "$d/plan_b2d.json" ] || die "기준 평가 없음: $d/{results.pkl,plan_b2d.json}"; done
strict_check "$MCFG" "$INIT"
strict_check "$TEST_CFG" "$INIT"
for d in "$OUT" "${OUT}_repeat"; do
    if [ -e "$d" ] && [ ! -f "$d/$OWN_MARK" ]; then die "$d 가 이미 있고 이 체인이 만든 폴더가 아니다 — 덮어쓰지 않음"; fi
done
if [ "$DRY" = 1 ]; then
    if gpu_ready; then log "[DRYRUN] GPU$GPU 지금 준비됨(여유 ≥ ${MIN_FREE_GB} GiB$([ "$ALLOW_SHARED" = 1 ] || echo ', 다른 프로세스 없음'))"
    else log "[DRYRUN] GPU$GPU 지금은 준비 안 됨(실제 실행이면 10분 간격 대기)"; fi
    log "=== DRYRUN 끝(폴더·잠금·로그 생성 없음, GPU 사용 없음) ==="; exit 0
fi

# ---------------------------------------------------------------- 1) 잠금·폴더·관문 복사
exec 7>"results/.$TAG.lock"; flock -n 7 || die "이 체인이 이미 실행 중(results/.$TAG.lock)"
for d in $RD $GATES $WD $RD/verify; do claim_dir "$d"; done
for f in g1.json b0_stats.json mu_ref.npz; do
    [ -f "$GATES/$f" ] || cp "$OLD_GATES/$f" "$GATES/$f"
    cmp -s "$OLD_GATES/$f" "$GATES/$f" || die "$GATES/$f 가 기존 관문 파일과 다르다"
done
# 수정(2026-11-25): 검토 B — 판정·보상 코드 고정. 기동 시 sha256 을 남기고 판정 직전에 같은지 확인한다(다르면 정지)
CODE_PIN=(tools/b2d/lateral_openloop_b2d.py tools/b2d/summarize_openloop_plan.py $GL/b2d_reward_lateral.py $GL/train_loop_lateral.py \
          $GL2/b2d_reward_lateral_v2.py $GL2/train_loop_lateral_v2.py $GL2/diag_spat_drift.py $G/train_loop.py $G/b2d_advantage.py $G/b2d_reward.py \
          $G/b2d_policy.py $G/b2d_rollout.py $GC/grpo_base.py $GC/full_s0.py $GC/b1_s0.py $GC1/grpo_base.py)
[ -f "$RD/CODE_SHA256.txt" ] || sha256sum "${CODE_PIN[@]}" > "$RD/CODE_SHA256.txt" || die "코드 sha256 기록 실패"
JUDGE_PIN=(tools/b2d/lateral_openloop_b2d.py tools/b2d/summarize_openloop_plan.py $GL/b2d_reward_lateral.py $G/b2d_reward.py)   # 판정이 import 하는 것만 판정 직전 확인
[ -f "$RD/JUDGE_SHA256.txt" ] || sha256sum "${JUDGE_PIN[@]}" > "$RD/JUDGE_SHA256.txt" || die "판정 코드 sha256 기록 실패"
[ -f "$GATES/PROVENANCE.txt" ] || echo "g1.json·b0_stats.json·mu_ref.npz = $OLD_GATES 사본(같은 시작 체크포인트·같은 샘플러; κ 규칙의 최소 후보 0.5 가 이미 선택됨)" > "$GATES/PROVENANCE.txt"

# ---------------------------------------------------------------- 2) σ_ref
if [ ! -f "$GATES/sigma_ref.json" ]; then
    if [ "$SIGMA_MODE" = reuse ]; then
        cp "$OLD_GATES/sigma_ref.json" "$GATES/sigma_ref.json"
        echo "sigma_ref: 기존 $($PY -c "import json;print(json.load(open('$OLD_GATES/sigma_ref.json'))['sigma_ref'])") 재사용(SIGMA_MODE=reuse, 재측정 없음)" >> "$GATES/PROVENANCE.txt"
    else
        with_retry "σ_ref 측정(B1 + 횡 항 v2, κ $KAPPA, $SIGMA_K step)" "$GATES/sigma" "${TLL[@]}" $GC/b1_s0.py --model-config $MCFG --init-ckpt "$INIT" \
            --work-dir "$GATES/sigma_wd" --gates-dir "$GATES" --kappa "$KAPPA" --measure-sigma-ref $SIGMA_K --no-resume || die "σ_ref 측정 실패"
        SR_NEW=$($PY -c "import json;print(json.load(open('$GATES/sigma_wd/sigma_ref.json'))['sigma_ref'])") || die "재측정 σ_ref 읽기 실패"
        SR_OLD=$($PY -c "import json;print(json.load(open('$OLD_GATES/sigma_ref.json'))['sigma_ref'])") || die "기존 σ_ref 읽기 실패"
        echo "sigma_ref: 기존 $SR_OLD ($OLD_GATES/sigma_ref.json), 재측정 $SR_NEW ($GATES/sigma_wd/sigma_ref.json; 새 보상, 같은 규칙 NAVSIM G2-5, B1 10 step, 시작 0.15)" \
            >> "$GATES/PROVENANCE.txt"
        # 가드: 재측정 값이 기존의 4 배 이상 또는 1/4 이하면 정지(보상 변경만으로 이만큼 바뀌면 측정·코드 확인이 먼저)
        $PY -c "import sys;n,o=float('$SR_NEW'),float('$SR_OLD');r=max(n/o,o/n);print(f'σ_ref 비 {r:.3g}');sys.exit(0 if r<4 else 1)" \
            || die "재측정 σ_ref $SR_NEW 가 기존 $SR_OLD 와 4 배 이상 다르다 — 학습하지 않음($GATES/sigma_wd 확인)"
        { cp "$GATES/sigma_wd/sigma_ref.json" "$GATES/sigma_ref.json.tmp" && mv "$GATES/sigma_ref.json.tmp" "$GATES/sigma_ref.json"; } || die "sigma_ref.json 복사 실패"
    fi
fi
log "관문: κ $KAPPA, σ_ref $($PY -c "import json;print(json.load(open('$GATES/sigma_ref.json'))['sigma_ref'])") (11-12 1.697, 11-24 재측정 0.8485)"

# ---------------------------------------------------------------- 3) 학습
rc=0
if [ -f "$WD/DONE" ] || [ -f "$WD/G3_STOP.json" ]; then log "$RUN 학습 이미 끝 — 넘어감"; else
    with_retry "GRPO 횡 항 v2 $RUN" "$WD/train" "${TLL[@]}" $GC/$RUN.py --model-config $MCFG --init-ckpt "$INIT" --work-dir "$WD" --gates-dir "$GATES" || rc=$?
fi
[ -f "$WD/G3_STOP.json" ] && log "[G3 중단 기록] $RUN: $(tr '\n' ' ' < "$WD/G3_STOP.json") — 중단 시점 EMA 로 평가(판정에 표시)"
[ -f "$WD/final_ema.pth" ] || die "$WD/final_ema.pth 없음(rc=$rc)"
strict_check "$TEST_CFG" "$WD/final_ema.pth"

# ---------------------------------------------------------------- 4) 결정적 개방루프 평가(B2D val, 기존 GRPO 평가와 같은 명령)
eval_one() {  # $1 출력 폴더
    local o=$1
    claim_dir "$o"
    if [ ! -f "$o/.infer_done" ]; then
        until gpu_ready; do log "GPU$GPU 준비 안 됨 — 10분 뒤 재확인"; sleep 600; done
        run_gpu_job "$RD/eval_$(basename "$o")_$(date +%m%d_%H%M%S).log" env LAT_RUN_COPY=1 bash "$SELF" __eval "$WD/final_ema.pth" "$o" || die "$o 평가 실패"
        [ -f "$o/.infer_done" ] || die "$o 추론 완료 표식 없음"
    fi
}
eval_one "$OUT"
PYTHONPATH=. $PY tools/b2d/summarize_openloop_plan.py "$OUT/results.pkl" --out "$OUT/plan_b2d.json" || die "요약 실패"
if [ "$REPEAT" = 2 ]; then
    eval_one "${OUT}_repeat"
    PYTHONPATH=. $PY tools/b2d/summarize_openloop_plan.py "${OUT}_repeat/results.pkl" --out "${OUT}_repeat/plan_b2d.json" --compare "$OUT/results.pkl" \
        || die "결정성 검사 실패(${OUT}_repeat)"
fi

# ---------------------------------------------------------------- 5) 횡 지표·사전 고정 합격 판정(CPU)
V=$RD/verify
[ -f "$V/gt_val.npz" ] || CUDA_VISIBLE_DEVICES="" PYTHONPATH=. $PY tools/b2d/lateral_openloop_b2d.py gt --config "$TEST_CFG" --out "$V/gt_val.npz" || die "GT 재구성 실패"
for pair in "sft:$EV_SFT" "grpo:$EV_GRPO" "new:$OUT"; do
    nm=${pair%%:*}; d=${pair#*:}
    [ -f "$V/lat_$nm.json" ] || CUDA_VISIBLE_DEVICES="" PYTHONPATH=. $PY tools/b2d/lateral_openloop_b2d.py metric "$d/results.pkl" --gt "$V/gt_val.npz" \
        --out "$V/lat_$nm.json" || die "지표 실패: $d"
done
sha256sum -c --quiet "$RD/JUDGE_SHA256.txt" || die "판정 코드가 기동 시와 다르다($RD/JUDGE_SHA256.txt) — 판정하지 않음(학습·평가 산출물은 남아 있다)"
CUDA_VISIBLE_DEVICES="" PYTHONPATH=. $PY tools/b2d/lateral_openloop_b2d.py decide --new "$V/lat_new.json" --sft "$V/lat_sft.json" --grpo "$V/lat_grpo.json" \
    --new-plan "$OUT/plan_b2d.json" --grpo-plan "$EV_GRPO/plan_b2d.json" --out "$V/verdict.json" || die "판정 실패"
VERD=$($PY -c "import json;print(json.load(open('$V/verdict.json'))['verdict'])")
[ -f "$WD/G3_STOP.json" ] && VERD="$VERD (G3 중단 런)"
echo "$(date) $VERD" > "$RD/DONE"
log "=== 완료: 판정 $VERD — $V/verdict.json, $OUT/plan_b2d.json ==="
# 보고 전용(판정에 쓰지 않음, 판정·DONE 을 먼저 쓴 뒤 — 수정(2026-11-25): 검토 B, 보고 단계 실패가 판정 기록을 막지 않게): 11-24 런 지표와 선택 손해 분해(SFT 기준 — 새 모델, 11-24 런)
[ -f "$V/lat_lat1124.json" ] || CUDA_VISIBLE_DEVICES="" PYTHONPATH=. $PY tools/b2d/lateral_openloop_b2d.py metric "$EV_LAT1/results.pkl" --gt "$V/gt_val.npz" \
    --out "$V/lat_lat1124.json" || die "[보고 전용] 지표 실패: $EV_LAT1 (판정은 이미 기록됨)"
for pair in "sft:$EV_SFT" "new:$OUT" "lat1124:$EV_LAT1"; do
    nm=${pair%%:*}; d=${pair#*:}
    [ -f "$V/modes_$nm.npz" ] || CUDA_VISIBLE_DEVICES="" PYTHONPATH=. $PY $GL2/diag_spat_drift.py extract "$d/results.pkl" --out "$V/modes_$nm.npz" || die "[보고 전용] 모드 추출 실패: $d (판정은 이미 기록됨)"
done
CUDA_VISIBLE_DEVICES="" PYTHONPATH=. $PY $GL2/diag_spat_drift.py decompose --ref "$V/modes_sft.npz" --new "$V/modes_new.npz" --new2 "$V/modes_lat1124.npz" \
    --gt "$V/gt_val.npz" --out "$V/decompose_report_only.json" > "$V/decompose_report_only.log" 2>&1 || die "[보고 전용] 선택 손해 분해 실패 (판정은 이미 기록됨)"
log "보고 전용 분해 끝: $V/decompose_report_only.json"
