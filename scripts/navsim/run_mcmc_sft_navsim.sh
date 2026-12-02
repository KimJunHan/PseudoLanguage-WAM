#!/bin/bash
# 수정(2026-11-06): 사용자 결정 "NAVSIM MCMC SFT" — 새 체인(기동하지 않음; 기동은 사용자 승인 사항, 독립 검토 2회 뒤).
#   설계 docs/mcmc_sft_navsim_plan.md. 파이프라인 stage2 → MCMC SFT → (이후) GRPO. 안전 규칙은 scripts/navsim/run_v2_teacher_e3_nuim_20261105.sh 와 같다:
#   hipad_env.sh 를 스크립트 안에서 source, set -u 아래 ${VAR:-}, 모든 실패 = 정지(die), 이 체인 표식이 없는 기존 results/·evaluation/ 폴더는
#   덮어쓰지 않음, GPU 프로세스 정리는 PID(setsid 프로세스 그룹)로만, CHAIN_DRYRUN=1 이면 정적 검사·대기 조건 1회 확인 뒤 끝(GPU 사용 없음).
#   GPU 는 3 만 쓴다(NAVSIM 전용). GPU1·GPU2 는 확인하지도 쓰지도 않는다.
#   순서:
#     0) 정적 검사: SFT config(check_sft_configs_navsim.py configs), 2단계 config max_iters = 129,060 · sft_base load_from = 그 EMA,
#        NAVSIM 채점 환경(navsim_env.sh: python·devkit·지도·openscene·navtest/navtrain metric cache), navtest info.
#     1) 대기: 2단계 EMA results/$S2/iter_129060_ema.pth 가 있고 2단계 체인 잠금(results/.${S2}_chain.lock)이 풀림(= 그 체인의 쓰기 끝),
#        CPU 로 열어 state_dict 확인 → results/.rescore_fix_applied(덤프의 rescore 전후 logit·평가 추론이 고친 rescore 를 쓰게).
#     2) 덤프(GPU3): tools/mcmc_sft/dump_plan_modes_navsim.py — navtrain 152,495 프레임, 샤드 재개 지원.
#     3) 정답 생성(CPU 16 워커, navsim env): tools/mcmc_sft/gen_mcmc_targets_navsim.py → $TARGET_DIR(진행 파일로 재개 지원).
#     4) 학습(GPU3, 순차): RUNS = "군:학습 시드" 목록. 각 25,812 micro-iter → EMA 변환 → navtest 추론(EMA) →
#        EPDMS(tools/navsim/run_navsim_eval_cpu8.sh, 워커 8). EVAL_RAW=1 이면 원 가중치도.
#   # 수정(2026-11-06): 사용자 결정 "GT-SFT 군 제거 → randc, MCMC 시드 3 개" — 기본 RUNS="mcmc:0 randc:0 base:0 mcmc:1 mcmc:2"
#     (GRPO 는 MCMC 시드 0 모델에서 시작 → 시드 0 먼저). 시드 = 학습 시드(tools/train.py --seed)만; 정답 파일은 군마다 하나(체인 난수 시드 고정
#     20261106) — nuScenes scripts/nuscenes/run_mcmc_sft_v23_20261105.sh 와 같은 방식. 폴더 이름 끝에 _s<시드>. #이전 RUNS="mcmc gt base"(시드 0 고정)
#   # 수정(2026-11-06): 검토 반영 — 덤프 재시도는 시그널 종료(rc ≥ 128) 또는 명시적 일시 오류(입출력·데이터 로더 워커 강제 종료)만. 그 밖 실패 = 정지.
#   사용: setsid nohup bash scripts/navsim/run_mcmc_sft_navsim.sh > results/cloud_gpu3_navsim_mcmc_sft.log 2>&1 < /dev/null &
#   ⚠ 실질 학습 기동은 사용자 승인 사항.
source /home1/irteam/data-vol1/hipad_env.sh || { echo "hipad_env.sh source 실패"; exit 1; }
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
set -e
export CUDA_VISIBLE_DEVICES=3
export OMP_NUM_THREADS=8
GPU=3
DRY=${CHAIN_DRYRUN:-0}
RUNS=${RUNS:-"mcmc:0 randc:0 base:0 mcmc:1 mcmc:2"}  # 수정(2026-11-06): 사용자 결정 "GT-SFT 군 제거 → randc, MCMC 시드 3 개" #이전 "mcmc gt base"
EVAL_RAW=${EVAL_RAW:-0}
GEN_WORKERS=${GEN_WORKERS:-16}
C=configs/navsim/v2_teacher/stage2
SC=$C/mcmc_sft
# 수정(2026-11-09): GT 필터 2단계(docs/navsim_gt_filter_20261109.md, 체인 scripts/navsim/run_v2_teacher_e3_nuim_gtfilt_20261109.sh)로 교체
S2=hipad_navsim_laq_v2_teacher_stage2_e3_nuim_gtfilt   # #이전 hipad_navsim_laq_v2_teacher_stage2_e3_nuim
S2_CFG=$C/train_e3_nuim_gtfilt.py                      # #이전 $C/train_e3_nuim.py
TEST_CFG=$C/test_e3_nuim.py
M2=129060
MAXIT=25812
BASE_CK=results/$S2/iter_${M2}_ema.pth
S2_LOCK=results/.${S2}_chain.lock
RESCORE_MARK=results/.rescore_fix_applied
DUMP_DIR=results/mcmc_sft_navsim/dump_navtrain_s2e3nuim_gtfilt_ema   # 수정(2026-11-09): #이전 dump_navtrain_s2e3nuim_ema
TARGET_DIR=results/mcmc_sft_navsim/s2e3nuim_gtfilt_ema_v1            # 수정(2026-11-09): #이전 s2e3nuim_ema_v1
NAVTRAIN_INFO=data/infos/navsim_20261019/navsim_navtrain.pkl
INFOS=data/infos/navsim_20261019/navsim_navtest.pkl
NAVSIM_ENV_SH=scripts/navsim/navsim_env.sh
OWN_MARK=.chain_navsim_mcmc_sft
PYB=$(dirname "$PY")
declare -A CFG=([mcmc]=sft_mcmc [base]=sft_base [randc]=sft_randc)  # 수정(2026-11-06): 사용자 결정 "GT-SFT 군 제거" #이전 [gt]=sft_gt 포함

exec 7>"results/.navsim_mcmc_sft_chain.lock"; flock -n 7 || die "이 스크립트가 이미 실행 중"
check_gpu 0
# 수정(2026-11-06): 사용자 결정 "MCMC 시드 3 개" — RUNS 항목 = 군:시드. #이전 군 이름만(mcmc|gt|base|randc)
ARMS_IN_RUNS=""
for r in $RUNS; do
    arm=${r%%:*}; sd=${r##*:}
    [ "$arm" != "$r" ] && [ -n "${CFG[$arm]:-}" ] || die "RUNS 의 '$r' — 군:시드(군 = mcmc|base|randc)"
    case "$sd" in ''|*[!0-9]*) die "RUNS 의 '$r' — 시드는 0 이상 정수" ;; esac
    ARMS_IN_RUNS="$ARMS_IN_RUNS $arm"
done
[ "$(printf '%s\n' $RUNS | sort | uniq -d)" = "" ] || die "RUNS 에 같은 군:시드 중복"
GEN_ARMS=mcmc; case " $ARMS_IN_RUNS " in *" randc "*) GEN_ARMS=mcmc,randc ;; esac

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

mark_ready() { [ -f "$1" ] || { log "  표식 없음: $1"; return 1; }; }

s2_ema_ready() {  # EMA 파일 + 2단계 체인 잠금 풀림 + CPU 로 열리는지
    [ -f "$BASE_CK" ] || { log "  2단계 EMA 없음: $BASE_CK"; return 1; }
    if [ -e "$S2_LOCK" ] && ! ( exec 9<"$S2_LOCK"; flock -n 9 ); then log "  $S2_LOCK 잠김(2단계 체인 실행 중)"; return 1; fi
    CUDA_VISIBLE_DEVICES="" $PY - "$BASE_CK" <<'PYEOF' || { log "  $BASE_CK 를 열 수 없다(쓰는 중이거나 손상)"; return 1; }
import sys, torch
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
sd = ck.get("state_dict", ck)
assert len(sd) > 100, len(sd)
PYEOF
}

claim_dir() {
    local d=$1
    if [ -e "$d" ] && [ ! -f "$d/$OWN_MARK" ]; then die "$d 가 이미 있고 이 체인이 만든 폴더가 아니다(표식 $OWN_MARK 없음) — 덮어쓰지 않음"; fi
    [ "$DRY" = 1 ] && return 0
    mkdir -p "$d"; [ -f "$d/$OWN_MARK" ] || echo "$(date) $0 pid $$" > "$d/$OWN_MARK"
}

run_gpu_job() {  # $1 로그, 나머지 = 명령. setsid 로 띄우고 끝나면 그 프로세스 그룹만 정리. 반환 = 명령 rc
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
    local try=0 lg drc  # 수정(2026-11-06): 검토 반영 #이전 local try=0 lg
    while : ; do
        wait_gpu_free
        lg="$DUMP_DIR/dump_try${try}_$(date +%m%d_%H%M%S).log"
        log "DUMP(GPU$GPU) $TEST_CFG $BASE_CK → $DUMP_DIR (try $try/$MAX_RETRY)"
        drc=0  # 수정(2026-11-06): 검토 반영 — rc 를 받아 재시도 판별에 쓴다
        run_gpu_job "$lg" env CUDA_VISIBLE_DEVICES=3 $PY tools/mcmc_sft/dump_plan_modes_navsim.py "$TEST_CFG" "$BASE_CK" \
                --out "$DUMP_DIR" --workers 8 --scenes_per_shard 500 || drc=$?
        [ "$drc" = 0 ] && break
        # 수정(2026-11-06): 검토 반영 — 결정적 검사 실패(SystemExit·RuntimeError 메시지 등)는 재시도해도 같다 → 정지.
        #   재시도 = 시그널 종료(rc ≥ 128: OOM killer·외부 kill) 또는 로그 끝의 명시적 일시 오류(입출력 오류·NAS 끊김·데이터 로더 워커 강제 종료)만.
        #   #이전: 오류 문자열(RuntimeError|SystemExit|…)이 없으면 무엇이든 재시도 — 메시지 없이 끝난 결정적 실패도 반복할 수 있었다.
        if [ "$drc" -lt 128 ] && ! tail -n 60 "$lg" | grep -qE "Input/output error|Errno 5\b|Stale file handle|Errno 116|DataLoader worker \(pid [0-9]+\) is killed"; then
            die "덤프 실패 rc=$drc — 시그널·일시 오류가 아니라 결정적 실패로 보고 정지($lg)"
        fi
        try=$((try + 1)); [ $try -gt "$MAX_RETRY" ] && die "덤프 재시도 초과($lg)"
        log "덤프 비정상 종료 rc=$drc(시그널·일시 오류) → 60초 뒤 샤드 재개"; sleep 60  # 수정(2026-11-06): 검토 반영 #이전 rc 기록 없음
    done
    grep -q "^\[완료\]" "$lg" || die "덤프 완료 줄 없음($lg)"
    touch "$DUMP_DIR/.dump_done"
}

gen_stage() {
    claim_dir "$TARGET_DIR"
    if [ -f "$TARGET_DIR/.gen_done" ]; then log "정답 생성 이미 완료 — 넘어감"; return 0; fi
    log "정답 생성(CPU $GEN_WORKERS 워커, arms=$GEN_ARMS) $DUMP_DIR → $TARGET_DIR"
    ( source $NAVSIM_ENV_SH && export PYTHONPATH=. && \
      $NAVSIM_PY tools/mcmc_sft/gen_mcmc_targets_navsim.py --dump "$DUMP_DIR" --info "$NAVTRAIN_INFO" \
          --metric_cache "$NAVSIM_EXP_ROOT/metric_cache_navtrain" --out "$TARGET_DIR" --arms "$GEN_ARMS" --workers "$GEN_WORKERS" \
    ) > "$TARGET_DIR/gen_$(date +%m%d_%H%M%S).log" 2>&1 || die "정답 생성 실패($TARGET_DIR/gen_*.log)"
    $PY - "$TARGET_DIR" "$GEN_ARMS" <<'PYEOF' || die "정답 파일 검사 실패"
import sys, json, numpy as np
d, arms = sys.argv[1], sys.argv[2].split(",")
for a in ["gt"] + arms:
    z = np.load(f"{d}/targets_{a}.npz")
    assert not bool(z["smoke"]) and len(z["token"]) == 152495 and z["gt_ego_plan_sft_2hz"].shape == (152495, 8, 2), a
st = json.load(open(f"{d}/stats.json"))
assert not st["smoke"] and st["n_run"] == st["status_counts"]["chain"], st["status_counts"]
print("정답 파일 확인:", st["status_counts"], {a: round(st[a]["accept_rate"], 3) for a in arms})
PYEOF
    touch "$TARGET_DIR/.gen_done"
}

infer_one() {  # $1 ckpt, $2 출력 폴더
    local ck=$1 out=$2
    claim_dir "$out"
    if [ ! -f "$out/.infer_done" ]; then
        wait_gpu_free
        run_eval "$TEST_CFG" "$ck" "$out" || die "$out 추론 실패"
        [ -f "$out/navsim_pred.pkl" ] || die "$out/navsim_pred.pkl 이 없다"
        touch "$out/.infer_done"
    fi
    if [ ! -f "$out/.epdms_done" ]; then
        log "EPDMS 채점(워커 8) → $out/epdms"
        ( source $NAVSIM_ENV_SH && bash tools/navsim/run_navsim_eval_cpu8.sh "$out/navsim_pred.pkl" "$out/epdms" "$INFOS" ) || die "$out EPDMS 채점 실패"
        touch "$out/.epdms_done"
    fi
}

train_arm() {  # $1 군, $2 학습 시드  # 수정(2026-11-06): 사용자 결정 "MCMC 시드 3 개" — 시드 인자, 폴더 이름 _s<시드> #이전 $1 군만, 이름에 시드 없음
    local arm=$1 seed=$2 cfg=$SC/${CFG[$1]}.py name=hipad_navsim_laq_v2_teacher_stage3_${CFG[$1]}_s$2 wd
    wd=results/$name
    [ -f "$cfg" ] || die "config 없음: $cfg"
    claim_dir "$wd"
    log "=== 군 $arm(${CFG[$arm]}) 시드 $seed → $wd ==="  # 수정(2026-11-06): 시드 표시
    if [ -f "$wd/iter_$MAXIT.pth" ] && [ -f "$wd/ema_iter_$MAXIT.pth" ]; then log "학습 이미 완료 — 넘어감"; else
        wait_gpu_free
        run_train "$cfg" "$wd" --seed "$seed" || die "학습 실패: $wd"  # 수정(2026-11-06): 사용자 결정 "MCMC 시드 3 개" — run_train 의 --seed 0 뒤에 붙여 덮어씀(argparse 마지막 값; nuScenes 체인과 같은 방식) #이전 시드 인자 없음(0)
        [ -f "$wd/iter_$MAXIT.pth" ] && [ -f "$wd/ema_iter_$MAXIT.pth" ] || die "$wd: iter_$MAXIT.pth / ema_iter_$MAXIT.pth 없음"
    fi
    [ -f "$wd/iter_${MAXIT}_ema.pth" ] || CUDA_VISIBLE_DEVICES="" $PY tools/ema_to_ckpt.py "$wd" $MAXIT --config "$cfg" || die "$arm EMA 변환 실패"
    [ -f "$wd/iter_${MAXIT}_ema.pth" ] || die "$wd/iter_${MAXIT}_ema.pth 없음"
    infer_one "$wd/iter_${MAXIT}_ema.pth" "evaluation/${name}_ema"
    [ "$EVAL_RAW" = 1 ] && infer_one "$wd/iter_$MAXIT.pth" "evaluation/$name"
    log "군 $arm 시드 $seed 완료: evaluation/${name}_ema/epdms"  # 수정(2026-11-06): 시드 표시
}

# ---------------------------------------------------------------- 0) 정적 검사
log "=== NAVSIM MCMC SFT 체인 시작 (GPU$GPU, RUNS=\"$RUNS\", GEN_ARMS=$GEN_ARMS, DRYRUN=$DRY) ==="
$PY tools/mcmc_sft/check_sft_configs_navsim.py configs > /dev/null || die "SFT config 검사 실패(tools/mcmc_sft/check_sft_configs_navsim.py configs)"
[ "$(cfg_val $S2_CFG 'c.runner.max_iters')" = "$M2" ] || die "2단계 config max_iters != $M2"
for r in $(printf '%s\n' $ARMS_IN_RUNS | sort -u); do  # 수정(2026-11-06): RUNS 의 군(시드 제외)마다 #이전 for r in $RUNS
    lf=$(cfg_val $SC/${CFG[$r]}.py "c.load_from") || die "config 읽기 실패: ${CFG[$r]}"
    [ "${lf#./}" = "$BASE_CK" ] || die "${CFG[$r]}.py load_from($lf) != $BASE_CK"
    [ "$(cfg_val $SC/${CFG[$r]}.py 'c.runner.max_iters')" = "$MAXIT" ] || die "${CFG[$r]}.py max_iters != $MAXIT"
    if [ "$r" != base ]; then
        tf=$(cfg_val $SC/${CFG[$r]}.py "c.data.train.plan_sft_target_file")
        [ "$tf" = "$TARGET_DIR/targets_$r.npz" ] || die "${CFG[$r]}.py 정답 경로 $tf != $TARGET_DIR/targets_$r.npz"
    fi
done
( source $NAVSIM_ENV_SH
  [ -x "${NAVSIM_PY:-}" ] && [ -d "${NAVSIM_DEVKIT_ROOT:-}" ] && [ -d "${NUPLAN_MAPS_ROOT:-}" ] && [ -d "${OPENSCENE_DATA_ROOT:-}" ] \
      && ls "${NAVSIM_METRIC_CACHE:-/nonexistent}"/metadata/*.csv >/dev/null 2>&1 \
      && ls "$NAVSIM_EXP_ROOT/metric_cache_navtrain"/metadata/*.csv >/dev/null 2>&1 ) || die "NAVSIM 채점 환경 확인 실패($NAVSIM_ENV_SH)"
[ -f "$INFOS" ] && [ -f "$NAVTRAIN_INFO" ] || die "info 없음: $INFOS / $NAVTRAIN_INFO"
for r in $RUNS; do
    a_=${r%%:*}; s_=${r##*:}  # 수정(2026-11-06): 군:시드 #이전 군만
    for d in results/hipad_navsim_laq_v2_teacher_stage3_${CFG[$a_]}_s$s_ evaluation/hipad_navsim_laq_v2_teacher_stage3_${CFG[$a_]}_s${s_}_ema; do
        if [ -e "$d" ] && [ ! -f "$d/$OWN_MARK" ]; then die "$d 가 이미 있고 이 체인이 만든 폴더가 아니다 — 덮어쓰지 않음"; fi
    done
done
for d in "$DUMP_DIR" "$TARGET_DIR"; do
    if [ -e "$d" ] && [ ! -f "$d/$OWN_MARK" ]; then die "$d 가 이미 있고 이 체인이 만든 폴더가 아니다 — 덮어쓰지 않음"; fi
done

# ---------------------------------------------------------------- 1) 대기
wait_until "NAVSIM 2단계 EMA $BASE_CK + 2단계 체인 종료" 1800 s2_ema_ready
wait_until "rescore 표식 $RESCORE_MARK" 600 mark_ready "$RESCORE_MARK"
wait_until "GPU$GPU 비어 있음" 600 gpu_idle $GPU
if [ "$DRY" = 1 ]; then log "=== DRYRUN 끝: 덤프·생성·학습 없이 종료 ==="; exit 0; fi

# ---------------------------------------------------------------- 2)–4)
dump_stage
gen_stage
for r in $RUNS; do train_arm "${r%%:*}" "${r##*:}"; done  # 수정(2026-11-06): 군:시드 #이전 train_arm "$r"
log "=== 완료: $(for r in $RUNS; do printf 'evaluation/hipad_navsim_laq_v2_teacher_stage3_%s_s%s_ema/epdms ' "${CFG[${r%%:*}]}" "${r##*:}"; done) ==="
