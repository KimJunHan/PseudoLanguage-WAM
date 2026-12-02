#!/bin/bash
# 수정(2026-11-09): scripts/b2d/run_v2_teacher_e3_nuim_20261106.sh(실행 중 PID 1758885 — 실행 중 파일을 같은 inode 로 덮어쓰면
#   bash 가 바뀐 바이트를 읽을 위험이 있어 무수정)를 복사한 새 파일. 옛 체인을 멈추고(교사 캐시 대기 중일 때) 이 파일로 재기동한다
#   (절차: docs/navsim_gt_filter_20261109.md §5). 바뀐 것은 GPU1 판정(gpu1_free)뿐:
#   (a) NAVSIM 1단계 폴더 = GT 필터 런 results/hipad_navsim_laq_v2_teacher_stage1_e3_nuim_ddp2_gtfilt(#이전 ..._ddp2 = 발산 런, 끝나지 않음
#       → 그 폴더를 보면 "NAVSIM 1단계 미완"으로 영구 판정). 마지막 iter 87,102 는 같음(GT 필터 config 의 max_iters 와 시작 시 대조).
#   (b) NAVSIM 학생 체인 프로세스 판정에 새 체인 run_v2_teacher_e3_nuim_gtfilt_20261109.sh 도 넣는다(옛 20261105 도 계속 봄).
#   (c) MCMC 체인 판정은 nuScenes MCMC 체인(scripts/nuscenes/run_mcmc_sft_*.sh, GPU1)만 — NAVSIM MCMC 체인(run_mcmc_sft_navsim.sh)은
#       GPU3 전용이라 GPU1 판정에서 뺀다(#이전 '^bash [^ ]*run_mcmc_sft_' 전부 → NAVSIM MCMC 가 도는 동안 DDP2 가 절대 선택되지 않음).
#   그 밖의 단계·이름·잠금·표식·포트는 원 스크립트와 같다(같은 잠금 results/.${S2}_chain.lock → 옛 체인이 살아 있으면 이 파일은 바로 정지).
#   사용: setsid nohup bash scripts/b2d/run_v2_teacher_e3_nuim_20261109.sh >> results/cloud_gpu2_b2d_v2_teacher_e3_nuim.log 2>&1 < /dev/null &
# 수정(2026-11-06): 사용자 결정 "B2D 학생 = 최종 레시피 + E2" — scripts/b2d/run_v2_teacher_20261101.sh(무수정)를 바탕으로 한 새 체인.
#   안전 규칙은 scripts/navsim/run_v2_teacher_e3_nuim_20261105.sh 와 같다: 실패하면 정지(조용한 건너뛰기 없음), 프로세스 정리는 PID
#   (torchrun 프로세스 그룹)로만, 이 체인 표식(.chain_b2d_v2_e3_nuim)이 없는 기존 results/·evaluation/ 폴더는 덮어쓰지 않음,
#   torchrun·학습 직전 대기 조건 재확인, hipad_env.sh 를 스크립트 안에서 source, 모든 로그 줄에 시각.
#   1단계 configs/b2d/v2_teacher/stage1/train_e3_nuim.py (nuImages + E3, FPN bf16·lr ×0.5, 1 GPU 16 × 누적 4, 176,064 micro-iter = step 44,016)
#        또는 train_e3_nuim_ddp2.py (GPU1+GPU2, 2 × 16 × 누적 2, 88,032 micro-iter = 같은 step 44,016 일정) → results/$S1
#   2단계 configs/b2d/v2_teacher/stage2/train_e3_nuim.py (E3 + E2 자차 상태 입력, 8 × 누적 4, 176,064 = step 44,016) GPU2 1장 → results/$S2
#        load_from = 1단계 EMA 변환본 results/$S1/iter_<M1>_ema.pth (tools/ema_to_ckpt.py --config; 1 GPU 는 config 값과 대조,
#        DDP2 는 --cfg-options 로 넘김 — 2단계 config 무수정).
#   평가(개방루프): 1단계 det·map / 2단계 계획, 원 가중치·EMA 각각 → evaluation/<run>_openloop, evaluation/<run>_ema_openloop
#        (stage{1,2}/test_e3_nuim.py). 보고 가중치 = EMA(사전 고정, 원 가중치 함께 보고).
#   폐쇄루프(CARLA Driving Score)는 이 스크립트에 없다(scripts/b2d/closedloop_eval.sh, 별도 결정; E2 모델은 에이전트가 교사 갱신 시점의
#        자차 상태 숫자를 metas["ego_input"] 로 넘기도록 고쳐야 한다 — 미구현).
#   대기(순서대로): (1) B2D 교사 체인 완료 = 로그 마지막 단계 줄 "===== B2D 교사 체인 완료"(캐시 검사 rc=0 뒤에만 찍힘) + $CACHE/_index
#        + 체인 잠금 해제 + extract_teacher_cache_b2d.py 프로세스 없음 (마지막 줄이 "[중단]" 이면 정지)
#        (2) E2 표 data/infos/b2d_20261106/b2d_ego_input_{train,val}.pkl 존재 + 원본 GT jsonl sha256 일치 + 실제 캐시 색인 사상 검사(check_index)
#        (3) 학생 소스 패치 표식 results/.student_patch_v2_applied
#        (4) GPU2 비어 있음 (DDP2 면 + GPU1 조건, 아래)
#   S1_MODE (기본 1gpu):
#        1gpu         = GPU2 1장.
#        ddp2_if_free = 1단계 시작 시점에 GPU1 이 비어 있으면(5분 간격 2회: GPU1 계산 프로세스 0, NAVSIM 1단계 torchrun 없음,
#                       NAVSIM 학생 체인이 1단계 전(대기 중)이 아님, nuScenes MCMC SFT 체인 없음·잠금 해제) DDP2, 아니면 1gpu.
#        ddp2         = 위 GPU1 조건을 만족할 때까지 기다린 뒤 DDP2.
#        한 번 정해진 방식은 results/.b2d_v2_e3_nuim_s1_mode 에 기록하고 재실행 때 그대로 쓴다(다른 값이면 정지 — 학습 도중 전환 없음).
#   CHAIN_DRYRUN=1: 정적 검사 + 각 대기 조건을 1회씩만 확인·기록하고 학습 전에 끝낸다(GPU 사용 없음, 폴더·표식 생성 없음).
#   사용: setsid nohup bash scripts/b2d/run_v2_teacher_e3_nuim_20261106.sh > results/cloud_gpu2_b2d_v2_teacher_e3_nuim.log 2>&1 < /dev/null &
#   ⚠ 실질 학습 기동은 사용자 승인 사항. 소스 수정(B2D 데이터셋 ego_input_file)은 독립 검토 2회 전 기동 금지.
source /home1/irteam/data-vol1/hipad_env.sh || { echo "hipad_env.sh source 실패"; exit 1; }
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
set -e
export CUDA_VISIBLE_DEVICES=2          # 1 GPU 학습·평가 = GPU2(B2D 전용). DDP2 torchrun 에만 1,2 를 따로 준다.
export OMP_NUM_THREADS=8
GPU=2
S1_GPUS=1,2
S1_MASTER_PORT=29683                   # 다른 스크립트(29655~29657, 29676, 29681)와 겹치지 않는 값
DRY=${CHAIN_DRYRUN:-0}
S1_MODE_REQ=${S1_MODE:-1gpu}
C=configs/b2d/v2_teacher
S1_BASE=hipad_b2d_laq_v2_teacher_stage1_e3_nuim
S2=hipad_b2d_laq_v2_teacher_stage2_e3_nuim
S1_CFG_1GPU=$C/stage1/train_e3_nuim.py
S1_CFG_DDP2=$C/stage1/train_e3_nuim_ddp2.py
S2_CFG=$C/stage2/train_e3_nuim.py
T1_CFG=$C/stage1/test_e3_nuim.py
T2_CFG=$C/stage2/test_e3_nuim.py
TEACHER_DIR=results/vla_teacher/b2d
CHAIN_LOG=$TEACHER_DIR/b2d_teacher_chain.log
CHAIN_LOCK=$TEACHER_DIR/.b2d_teacher_chain.lock
CACHE=data/bench2drive/laq_cache
EGO_DIR=data/infos/b2d_20261106
EGO_TOOL=tools/b2d/build_b2d_ego_input.py
GT_DIR=data/vla_teacher/b2d/gt_v2_sensor_b2d
PATCH_MARK=results/.student_patch_v2_applied
MCMC_LOCK=results/.mcmc_sft_chain.lock
NAVSIM_S1_DIR=results/hipad_navsim_laq_v2_teacher_stage1_e3_nuim_ddp2_gtfilt   # 수정(2026-11-09): (a) #이전 ..._stage1_e3_nuim_ddp2(발산 런)
NAVSIM_S1_CFG=configs/navsim/v2_teacher/stage1/train_e3_nuim_ddp2_gtfilt.py     # 수정(2026-11-09): (a) 마지막 iter 대조용
NAVSIM_CHAIN_RE='^(/usr)?(/bin/)?bash [^ ]*run_v2_teacher_e3_nuim_(20261105|gtfilt_20261109)\.sh'   # 수정(2026-11-09): (b)
NAVSIM_S1_LAST=87102
MODE_FILE=results/.b2d_v2_e3_nuim_s1_mode
OWN_MARK=.chain_b2d_v2_e3_nuim
PYB=$(dirname "$PY")
S2_INIT=${S2_INIT:-ema}
case "$S2_INIT" in ema|raw) ;; *) die "S2_INIT=$S2_INIT (ema 또는 raw)" ;; esac
[ "$S2_INIT" = raw ] && S2=${S2}_s1raw
case "$S1_MODE_REQ" in 1gpu|ddp2_if_free|ddp2) ;; *) die "S1_MODE=$S1_MODE_REQ (1gpu | ddp2_if_free | ddp2)" ;; esac
case "$DRY" in 0|1) ;; *) die "CHAIN_DRYRUN=$DRY (0 또는 1)" ;; esac
[ -x "$PYB/torchrun" ] || die "torchrun 없음: $PYB/torchrun"
exec 7>"results/.${S2}_chain.lock"; flock -n 7 || die "이 스크립트가 이미 실행 중(results/.${S2}_chain.lock)"
check_gpu 0

cfg_val() {  # $1 config, $2 파이썬 식(c = Config) — custom_imports 없이 값만 읽는다
    $PY - "$1" "$2" <<'PYEOF'
import sys
from mmcv import Config
c = Config.fromfile(sys.argv[1], import_custom_modules=False)
print(eval(sys.argv[2]))
PYEOF
}

ema_rule_check() {  # $1 config — EMA decay·ramp 가 step 규칙(창 5000 × step/43900, ramp 2000 × step/43900)과 같은지
    $PY - "$1" <<'PYEOF' || die "$1: EMA decay/ramp/update_every 가 step 규칙과 다르다"
import sys
from mmcv import Config
c = Config.fromfile(sys.argv[1], import_custom_modules=False)
h = [x for x in c.custom_hooks if x["type"] == "EMASidecarHook"]
assert len(h) == 1, h
h = h[0]; acc = c.optimizer_config.cumulative_iters
assert h["update_every"] == acc, (h["update_every"], acc)
steps = c.runner.max_iters // acc
assert steps * acc == c.runner.max_iters
dec = round(1 - 1 / (5000 * steps / 43900), 6); ramp = round(2000 * steps / 43900)
print(f"  EMA {sys.argv[1]}: step {steps}, decay {h['decay']} (규칙 {dec}), ramp {h['ramp_steps']} (규칙 {ramp}), update_every {acc}")
assert abs(h["decay"] - dec) < 1e-9 and h["ramp_steps"] == ramp
PYEOF
}

wait_until() {  # $1 이름, $2 간격(초), $3.. 확인 명령(0 = 준비됨). DRY 면 1회만 확인·기록하고 돌아간다.
    local name=$1 iv=$2; shift 2
    while : ; do
        if "$@"; then log "[대기 통과] $name"; return 0; fi
        if [ "$DRY" = 1 ]; then log "[DRYRUN] $name: 아직 준비 안 됨(실제 실행이면 ${iv}초 간격으로 대기)"; return 0; fi
        log "$name 대기 → ${iv}초 뒤 다시 확인"; sleep "$iv"
    done
}

cache_ready() {
    local last=""
    [ -f "$CHAIN_LOG" ] || { log "  교사 체인 로그 없음: $CHAIN_LOG"; return 1; }
    last=$(grep -E "^\[[^]]+\] (=====|\[중단\])" "$CHAIN_LOG" | tail -1 || true)
    case "$last" in
        *"===== B2D 교사 체인 완료"*)
            [ -d "$CACHE/_index" ] || die "체인 완료인데 $CACHE/_index 가 없다"
            if pgrep -f "extract_teacher_cache_b2d.py" > /dev/null; then log "  체인 완료 줄은 있으나 extract_teacher_cache_b2d.py 프로세스가 돈다"; return 1; fi
            if [ -e "$CHAIN_LOCK" ] && ! ( exec 9<"$CHAIN_LOCK"; flock -n 9 ); then log "  체인 완료 줄은 있으나 $CHAIN_LOCK 잠김(재실행 중?)"; return 1; fi
            log "  교사 캐시: $last"; return 0 ;;
        *"[중단]"*) die "B2D 교사 체인이 중단돼 있다: $last — 체인 재기동·완료 후 이 스크립트를 다시 실행" ;;
    esac
    log "  교사 체인 미완료: ${last:-완료/중단 줄 없음} (최근: $(grep -E '^\[' "$CHAIN_LOG" | tail -1 | cut -c1-160))"; return 1
}

ego_pkl_ready() {  # 표 존재 + 원본 GT 해시 일치(캐시 색인 검사는 캐시 준비 뒤 ego_index_check 에서)
    local sp
    for sp in train val; do
        [ -f "$EGO_DIR/b2d_ego_input_$sp.pkl" ] || { log "  E2 표 없음: $EGO_DIR/b2d_ego_input_$sp.pkl"; return 1; }
        $PY -I - "$EGO_DIR/b2d_ego_input_$sp.pkl" "$GT_DIR/teacher_gt_b2d_$sp.jsonl" <<'PYEOF' || die "E2 표 $sp 의 출처 GT 해시가 지금 GT 와 다르다 — $EGO_TOOL build 로 다시 만들 것"
import hashlib, pickle, sys
m = pickle.load(open(sys.argv[1], "rb"))["metadata"]   # 저장소 자체 산출물
h = hashlib.sha256(open(sys.argv[2], "rb").read()).hexdigest()
print(f"  E2 표 {sys.argv[1]}: n {m['n']}, 결측 {m['n_unavailable']}, GT sha256 {'일치' if h == m['source_sha256'] else '불일치'}")
sys.exit(0 if h == m["source_sha256"] else 1)
PYEOF
    done
}

ego_index_check() {  # 실제 교사 캐시 색인으로 10 Hz → 키프레임 사상이 E2 표와 같은지(학생 로더와 같은 규칙)
    local sp
    for sp in train val; do
        $PY -I $EGO_TOOL check_index "$EGO_DIR/b2d_ego_input_$sp.pkl" "$CACHE" || die "E2 표 $sp 사상이 캐시 색인과 다르다"
    done
}

mark_ready() { [ -f "$1" ] || { log "  표식 없음: $1"; return 1; }; }

gpu_idle() {  # $1 GPU 번호 — 계산 프로세스 0 개면 0
    local a
    a=$(nvidia-smi -i "$1" --query-compute-apps=pid --format=csv,noheader) || die "nvidia-smi 실패(GPU$1)"
    [ -z "$a" ] && return 0
    log "  GPU$1 사용 중(PID $(echo $a | tr '\n' ' '))"; return 1
}

gpu1_free() {  # GPU1 비어 있음 + NAVSIM 1단계 torchrun 없음 + NAVSIM 학생 체인이 1단계 전 대기 중이 아님 + MCMC 체인 없음
    local ok=0
    gpu_idle 1 || ok=1
    if pgrep -f "tools/train.py configs/navsim/v2_teacher/stage1/" > /dev/null; then
        log "  NAVSIM 1단계 학습 프로세스: $(pgrep -f 'tools/train.py configs/navsim/v2_teacher/stage1/' | tr '\n' ' ')"; ok=1
    fi
    if pgrep -f "$NAVSIM_CHAIN_RE" > /dev/null \
       && ! { [ -f "$NAVSIM_S1_DIR/iter_$NAVSIM_S1_LAST.pth" ] && [ -f "$NAVSIM_S1_DIR/ema_iter_$NAVSIM_S1_LAST.pth" ]; }; then
        log "  NAVSIM 학생 체인이 돌고 있고 그 1단계(GPU1+3)가 아직 끝나지 않음 — GPU1 을 쓰지 않는다"; ok=1
    fi
    # 수정(2026-11-09): (c) nuScenes MCMC 체인만 #이전 pgrep -f '^(/usr)?(/bin/)?bash [^ ]*run_mcmc_sft_'(NAVSIM MCMC 포함)
    local mp
    mp=$(pgrep -af '^(/usr)?(/bin/)?bash [^ ]*run_mcmc_sft_' | grep -v 'run_mcmc_sft_navsim\.sh' | awk '{print $1}' | tr '\n' ' ' || true)
    if [ -n "${mp// /}" ]; then log "  nuScenes run_mcmc_sft_ 프로세스: $mp"; ok=1; fi
    if [ -e "$MCMC_LOCK" ] && ! ( exec 9<"$MCMC_LOCK"; flock -n 9 ); then log "  $MCMC_LOCK 잠김"; ok=1; fi
    return $ok
}

gpu1_free_twice() {
    gpu1_free || return 1
    [ "$DRY" = 1 ] && return 0
    sleep 300; gpu1_free
}

claim_dir() {  # 덮어쓰기 방지 — 이 체인 표식 없는 기존 폴더면 정지, 아니면 만들고 표식
    local d=$1
    if [ -e "$d" ] && [ ! -f "$d/$OWN_MARK" ]; then die "$d 가 이미 있고 이 체인이 만든 폴더가 아니다(표식 $OWN_MARK 없음) — 덮어쓰지 않음"; fi
    [ "$DRY" = 1 ] && return 0
    mkdir -p "$d"; [ -f "$d/$OWN_MARK" ] || echo "$(date) $0 pid $$" > "$d/$OWN_MARK"
}

train_s1_ddp2() {  # 1단계 DDP2(GPU1+2) 처음부터 / latest.pth 가 있으면 그 체크포인트에서 재개
    local wd=results/$S1 try=0 rc tlog R n TP
    if [ -f "$wd/iter_$M1.pth" ] && [ -f "$wd/ema_iter_$M1.pth" ]; then log "$S1 학습 이미 완료(iter_$M1·ema_iter_$M1 있음) — 학습 단계 넘어감"; return 0; fi
    check_fp32 "$S1_CFG"
    while : ; do
        local args=(--launcher pytorch --no-validate --work-dir "$wd" --seed 0)
        R=none
        if [ -e "$wd/latest.pth" ]; then
            R=$(readlink -f "$wd/latest.pth"); n=$(basename "$R" .pth); n=${n#iter_}
            [ -f "$wd/ema_iter_$n.pth" ] || die "재개 체크포인트 $R 의 EMA 짝(ema_iter_$n.pth)이 없다"
            args+=(--resume-from "$R")
        fi
        until gpu_idle 1 && gpu_idle 2 && gpu1_free; do log "torchrun 직전 GPU1/GPU2 또는 다른 체인 사용 중 — 10분 뒤 재확인"; sleep 600; done
        tlog="$wd/train_stdout_try${try}_$(date +%m%d_%H%M%S).log"
        log "TRAIN(DDP2 GPU$S1_GPUS, port $S1_MASTER_PORT) $S1_CFG → $wd (try $try/$MAX_RETRY, resume=$R)"
        CUDA_VISIBLE_DEVICES=$S1_GPUS OMP_NUM_THREADS=8 setsid "$PYB/torchrun" --nproc_per_node=2 --master_port=$S1_MASTER_PORT \
            tools/train.py "$S1_CFG" "${args[@]}" > "$tlog" 2>&1 < /dev/null 7>&- &
        TP=$!; rc=0; wait $TP || rc=$?
        # 남은 rank·로더 워커 정리 = torchrun PID 의 프로세스 그룹(setsid 로 PID = 그룹 번호)만
        kill -TERM -- -$TP 2>/dev/null || true; sleep 30; kill -KILL -- -$TP 2>/dev/null || true
        [ $rc -eq 0 ] && [ -f "$wd/iter_$M1.pth" ] && [ -f "$wd/ema_iter_$M1.pth" ] && { log "TRAIN DONE $wd"; return 0; }
        [ $rc -eq 0 ] && die "$S1: torchrun rc=0 인데 iter_$M1.pth / ema_iter_$M1.pth 가 없다($tlog)"
        if tail -n 400 "$tlog" | grep -qiE "FloatingPointError|fp16 strict|non-finite|nan or inf|비유한|is not finite|유한하지 않|EMA 파일이 없다|EMA\] .*맞지 않다|EMA\] .*설정이 지금과 다르다"; then
            die "$S1 수치 문제 또는 EMA 재개 오류로 정지(rc=$rc, $tlog) — 재개하지 않음"
        fi
        try=$((try + 1)); [ $try -gt "$MAX_RETRY" ] && die "$S1 재시도 초과 rc=$rc ($tlog)"
        [ -e "$wd/latest.pth" ] || die "$S1 비정상 종료 rc=$rc, 재개할 latest.pth 없음(첫 에폭 전 실패) — 원인 확인 후 수동 재시작($tlog)"
        log "$S1 비정상 종료 rc=$rc → 60초 후 재개 ($try/$MAX_RETRY)"; sleep 60
    done
}

train_stage() {  # $1 config, $2 run 이름, $3 max_iters, [나머지 = run_train 추가 인자] — GPU2 1장
    local cfg=$1 run=$2 mi=$3 wd=results/$2; shift 3
    if [ -f "$wd/iter_$mi.pth" ] && [ -f "$wd/ema_iter_$mi.pth" ]; then log "$run 학습 이미 완료 — 학습 단계 넘어감"; return 0; fi
    wait_until "GPU$GPU 비어 있음($run 학습 전)" 600 gpu_idle $GPU
    gpu_idle $GPU || die "GPU$GPU 재확인 실패($run 학습 직전)"
    run_train "$cfg" "$wd" "$@" || die "$run 학습 실패"
    [ -f "$wd/iter_$mi.pth" ] && [ -f "$wd/ema_iter_$mi.pth" ] || die "$run: iter_$mi.pth / ema_iter_$mi.pth 가 없다"
}

ema_convert() {  # $1 학습 config, $2 run, $3 iter — EMA 변환(CPU)
    local cfg=$1 run=$2 mi=$3 wd=results/$2
    [ -f "$wd/iter_${mi}_ema.pth" ] || CUDA_VISIBLE_DEVICES="" $PY tools/ema_to_ckpt.py "$wd" "$mi" --config "$cfg" || die "$run EMA 변환 실패"
    [ -f "$wd/iter_${mi}_ema.pth" ] || die "$run: iter_${mi}_ema.pth 가 없다"
}

eval_one() {  # $1 test config, $2 ckpt, $3 출력 폴더
    local tcfg=$1 ck=$2 out=$3
    claim_dir "$out"
    [ -f "$out/.done" ] && { log "$out 평가 이미 완료 — 넘어감"; return 0; }
    wait_until "GPU$GPU 비어 있음($out 평가 전)" 600 gpu_idle $GPU
    run_eval "$tcfg" "$ck" "$out" || die "$out 평가 실패"
    touch "$out/.done"
}

eval_both() {  # $1 test config, $2 학습 config, $3 run, $4 iter
    local tcfg=$1 cfg=$2 run=$3 mi=$4 wd=results/$3
    eval_one "$tcfg" "$wd/iter_$mi.pth" "evaluation/${run}_openloop"
    ema_convert "$cfg" "$run" "$mi"
    eval_one "$tcfg" "$wd/iter_${mi}_ema.pth" "evaluation/${run}_ema_openloop"
    log "$run 평가 완료: evaluation/${run}_openloop, evaluation/${run}_ema_openloop"
}

# ---------------------------------------------------------------- 정적 검사(시작 즉시)
M1G=$(cfg_val $S1_CFG_1GPU "c.runner.max_iters") || die "1단계 config 읽기 실패"
M1D=$(cfg_val $S1_CFG_DDP2 "c.runner.max_iters") || die "1단계 DDP2 config 읽기 실패"
NM=$(cfg_val $NAVSIM_S1_CFG "c.runner.max_iters") || die "NAVSIM 1단계 config 읽기 실패"   # 수정(2026-11-09): (a)
[ "$NM" = "$NAVSIM_S1_LAST" ] || die "NAVSIM 1단계 max_iters $NM != NAVSIM_S1_LAST $NAVSIM_S1_LAST"
M2=$(cfg_val $S2_CFG "c.runner.max_iters") || die "2단계 config 읽기 실패"
LF=$(cfg_val $S2_CFG "c.load_from") || die "2단계 load_from 읽기 실패"
[ "$M1G" = 176064 ] || die "1단계 config max_iters=$M1G (16 × 4 → 176,064 이어야 한다)"
[ "$M1D" = 88032 ] || die "1단계 DDP2 config max_iters=$M1D (2 × 16 × 2 → 88,032 이어야 한다)"
[ "$M2" = 176064 ] || die "2단계 config max_iters=$M2 (8 × 4 → 176,064 이어야 한다)"
S1G=$S1_BASE; S1D=${S1_BASE}_ddp2
[ "${LF#./}" = "results/$S1G/iter_${M1G}_ema.pth" ] || die "2단계 config load_from($LF) != results/$S1G/iter_${M1G}_ema.pth(1단계 1 GPU EMA 변환본)"
E2S=$(cfg_val $S2_CFG "c.model.head.onedecoder_head.get('ego_input_embed')") || die "2단계 ego_input_embed 읽기 실패"
case "$E2S" in *"'in_dims': 4"*) ;; *) die "2단계 config 에 E2(ego_input_embed) 없음: $E2S" ;; esac
for tc in $S2_CFG $T2_CFG; do
    EF=$(cfg_val $tc "(c.data.train.get('ego_input_file'), c.data.test.get('ego_input_file'), 'ego_input' in [t for t in c.data.test.pipeline if t['type']=='Collect'][0]['keys'])") || die "$tc 읽기 실패"
    [ "$EF" = "('$EGO_DIR/b2d_ego_input_train.pkl', '$EGO_DIR/b2d_ego_input_val.pkl', True)" ] || die "$tc: E2 데이터 설정 이상 $EF"
done
E2S1=$(cfg_val $S1_CFG_1GPU "c.model.head.onedecoder_head.get('ego_input_embed')")
[ "$E2S1" = None ] || die "1단계 config 에 E2 가 켜져 있다($E2S1) — 1단계에는 넣지 않는다"
for cf in $S1_CFG_1GPU $S1_CFG_DDP2 $S2_CFG; do ema_rule_check $cf; done
for f in $T1_CFG $T2_CFG $EGO_TOOL; do [ -f "$f" ] || die "없음: $f"; done

# 1단계 방식: 기록이 있으면 그것, 없으면 요청값(ddp2_if_free 는 1단계 시작 시점에 정함)
if [ -f "$MODE_FILE" ]; then
    S1_MODE_REC=$(cat "$MODE_FILE")
    case "$S1_MODE_REC" in 1gpu|ddp2) ;; *) die "$MODE_FILE 내용 이상: $S1_MODE_REC" ;; esac
    if [ "$S1_MODE_REQ" != ddp2_if_free ] && [ "$S1_MODE_REQ" != "$S1_MODE_REC" ]; then
        die "S1_MODE=$S1_MODE_REQ 인데 이전 실행이 $S1_MODE_REC 로 1단계를 정했다($MODE_FILE) — 학습 도중 전환하지 않음"
    fi
    S1_MODE_REQ=$S1_MODE_REC
fi
log "=== B2D v2 교사 학생(최종 레시피 + E2) 일괄 실행 시작 (S1_MODE=$S1_MODE_REQ, 1단계 $S1G/$S1D max_iters $M1G/$M1D, 2단계 GPU$GPU $S2 max_iters $M2, S2_INIT=$S2_INIT, DRYRUN=$DRY) ==="
for d in results/$S1G results/$S1D results/$S2 evaluation/${S1G}_openloop evaluation/${S1G}_ema_openloop evaluation/${S1D}_openloop \
         evaluation/${S1D}_ema_openloop evaluation/${S2}_openloop evaluation/${S2}_ema_openloop; do
    if [ -e "$d" ] && [ ! -f "$d/$OWN_MARK" ]; then die "$d 가 이미 있고 이 체인이 만든 폴더가 아니다 — 덮어쓰지 않음"; fi
done

# ---------------------------------------------------------------- 1단계 전 대기
wait_until "B2D 교사 캐시(체인 완료·검사 통과)" 1800 cache_ready
wait_until "E2 표 $EGO_DIR/b2d_ego_input_{train,val}.pkl" 600 ego_pkl_ready
if [ -d "$CACHE/_index" ]; then ego_index_check; else log "[DRYRUN] 캐시 색인 없음 — E2 표 색인 사상 검사는 실제 실행 때(캐시 준비 뒤) 한다"; fi
wait_until "학생 패치 표식 $PATCH_MARK" 600 mark_ready "$PATCH_MARK"
wait_until "GPU$GPU 비어 있음" 600 gpu_idle $GPU
case "$S1_MODE_REQ" in
    1gpu) S1_MODE_USE=1gpu ;;
    ddp2) wait_until "GPU1 비어 있음(DDP2, 5분 간격 2회)" 600 gpu1_free_twice; S1_MODE_USE=ddp2 ;;
    ddp2_if_free) if gpu1_free_twice; then S1_MODE_USE=ddp2; else S1_MODE_USE=1gpu; log "GPU1 조건 불충족 → 1단계 1 GPU(GPU2)"; fi ;;
esac
if [ "$S1_MODE_USE" = ddp2 ]; then S1=$S1D; S1_CFG=$S1_CFG_DDP2; M1=$M1D; else S1=$S1G; S1_CFG=$S1_CFG_1GPU; M1=$M1G; fi
log "1단계 방식 = $S1_MODE_USE ($S1_CFG → results/$S1, max_iters $M1)"
if [ "$DRY" = 1 ]; then log "=== DRYRUN 끝: 학습·평가 없이 종료(방식 기록·폴더 생성 없음) ==="; exit 0; fi
[ -f "$MODE_FILE" ] || echo "$S1_MODE_USE" > "$MODE_FILE"

# ---------------------------------------------------------------- 1단계 → EMA 변환 → 2단계 → 평가
claim_dir results/$S1
if [ "$S1_MODE_USE" = ddp2 ]; then train_s1_ddp2; else train_stage $S1_CFG "$S1" "$M1"; fi
ema_convert $S1_CFG "$S1" "$M1"

S2_ARGS=()
if [ "$S2_INIT" = ema ]; then
    S2_LF=results/$S1/iter_${M1}_ema.pth
    [ -f "$S2_LF" ] || die "1단계 EMA 가중치 없음: $S2_LF"
    [ "$S1_MODE_USE" = ddp2 ] && S2_ARGS=(--cfg-options "load_from=./$S2_LF")
else
    S2_LF=results/$S1/iter_$M1.pth
    [ -f "$S2_LF" ] || die "1단계 원 가중치 없음: $S2_LF"
    S2_ARGS=(--cfg-options "load_from=./$S2_LF")
fi
claim_dir results/$S2
if [ -f "results/$S2/.s2_init_from" ]; then
    [ "$(cat results/$S2/.s2_init_from)" = "$S2_LF" ] || die "results/$S2 는 다른 1단계 가중치($(cat results/$S2/.s2_init_from))로 시작했다 — 지금 $S2_LF"
else
    echo "$S2_LF" > "results/$S2/.s2_init_from"
fi
log "2단계 시작 가중치 = $S2_LF"
train_stage $S2_CFG "$S2" "$M2" ${S2_ARGS[@]+"${S2_ARGS[@]}"}
eval_both $T1_CFG $S1_CFG "$S1" "$M1"
eval_both $T2_CFG $S2_CFG "$S2" "$M2"
log "=== 완료: evaluation/{${S1},${S1}_ema,${S2},${S2}_ema}_openloop (폐쇄루프는 별도) ==="
