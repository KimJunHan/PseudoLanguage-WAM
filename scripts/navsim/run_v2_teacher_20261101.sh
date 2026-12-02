#!/bin/bash
# 수정(2026-11-01): D-3 준비(사용자 지시) — NAVSIM LaQ v2 학생(교사 캐시 7 폴더) 1단계 → 2단계 → navtest 추론·EPDMS 일괄 실행(GPU3).
#   모델: scripts/nuscenes/run_v2_teacher_s2_e3_20261031.sh 와 같은 틀(잠금·끝난 단계 건너뛰기·GPU 빌 때까지 대기·실패 시 정지).
#   0) 사전 검사(시작 즉시): EPDMS 채점에 필요한 devkit 환경변수(NAVSIM_PY_ENV, NAVSIM_DEVKIT_ROOT, OPENSCENE_DATA_ROOT,
#      NUPLAN_MAPS_ROOT, NUPLAN_MAP_VERSION, NAVSIM_EXP_ROOT) — 며칠 학습 뒤 채점에서 멈추지 않도록 먼저 확인.
#      교사 캐시 대기: NAVSIM 교사 체인(scripts/vla_teacher/chain_navsim_teacher_after_qa.sh, GPU3) 로그 마지막 "===== NAVSIM 교사 체인 완료"
#      + data/navsim/laq_cache/_index. 체인이 [중단] 으로 끝나 있으면 멈춘다.
#   1) 1단계 학습  configs/navsim/v2_teacher/stage1/train.py → results/$S1 (EMA 함께 저장)
#   2) 1단계 navtest 추론(원 / EMA) → evaluation/$S1{,_ema}/navsim_pred.pkl (1단계는 계획 손실 0 — EPDMS 채점은 하지 않음)
#   3) 2단계 학습  configs/navsim/v2_teacher/stage2/train.py → results/$S2 — (이전: 기본으로 막혀 있었다(NAVSIM_S2_ALLOW=1 필요):
#      config 주석 "NAVSIM 계획 프레임은 x 가 전진(norm_scale[0]=34), 모듈(plan_diffusion_map.py)은 norm_scale[1] 을 전진축으로 가정 —
#      전진축 옵션이 추가되기 전에는 2단계 학습 금지". 2026-11-01 현재 모듈에 그 옵션이 없다.)
#      수정(2026-11-01): 사용자 지시 — 모듈에 forward_axis 옵션을 넣고(기본 1 = nuScenes·B2D 비트 동일) NAVSIM 2단계 config 를 forward_axis=0
#        (+x 전진)으로 바꿔 금지를 풀었다(NAVSIM_S2_ALLOW 검사 삭제). 근거·수치: TODO.md 2026-11-01, configs/navsim/v2_teacher/stage2/train.py [주의].
#      초기 가중치: (이전) 기본 = config 의 load_from(1단계 원 가중치 latest.pth). S2_INIT=ema 이면 1단계 EMA 가중치.
#      수정(2026-11-01): 사용자 결정 — 2단계 시작 = 1단계 EMA(B2D D안과 같은 기본). 기본 S2_INIT=ema(config load_from =
#        results/$S1/iter_<1단계 max_iters>_ema.pth, 1단계 추론 단계에서 만든 변환본), S2_INIT=raw 이면 1단계 원 가중치(iter_<M1>.pth).
#   4) 2단계 navtest 추론 + EPDMS(원 / EMA) → evaluation/$S2{,_ema}/{navsim_pred.pkl,epdms/}
#   # 수정(2026-11-02, 독립 검토 2건): 순서 = 1단계 학습 → EMA 변환 → 2단계 학습 → 1단계 추론 → 2단계 추론·EPDMS. 보고 가중치 = EMA(사전 고정, 원 가중치 함께 보고;
#     navtest 는 시험 분할이라 원·EMA 중 고르지 않는다). EPDMS = tools/navsim/run_navsim_eval_cpu8.sh(워커 8, 캐시 재생성 금지)를
#     scripts/navsim/navsim_env.sh 를 source 한 하위 셸에서 부른다(run_navsim_eval.sh 는 워커 상한이 없어 CPU 128 개를 다 씀 — 금지).
#     먼저 source /home1/irteam/data-vol1/hipad_env.sh (navsim_env.sh 는 스크립트가 알아서 하위 셸에서만 쓴다).
#   사용: setsid nohup bash scripts/navsim/run_v2_teacher_20261101.sh > results/cloud_gpu3_navsim_v2_teacher.log 2>&1 < /dev/null &
#   ⚠ 실질 학습 기동은 사용자 승인 사항.
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
set -e
export CUDA_VISIBLE_DEVICES=3
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
GPU=3
C=configs/navsim/v2_teacher
S1=hipad_navsim_laq_v2_teacher_stage1
S2=hipad_navsim_laq_v2_teacher_stage2
CHAIN_LOG=results/vla_teacher/navsim_teacher_chain.log
CACHE=data/navsim/laq_cache
INFOS=data/infos/navsim_20261019/navsim_navtest.pkl
S2_INIT=${S2_INIT:-ema}   # 수정(2026-11-01): 사용자 결정 — 기본 ema(1단계 EMA 로 2단계 시작). ema | raw(1단계 원 가중치 iter_<M1>.pth)  #이전 기본 config(원 가중치)
case "$S2_INIT" in ema|raw) ;; *) echo "S2_INIT=$S2_INIT (ema 또는 raw)"; exit 1;; esac  # 수정(2026-11-01): config → raw(config load_from 이 이제 EMA)
[ "$S2_INIT" = raw ] && S2=${S2}_s1raw  # 수정(2026-11-02, 독립 검토 2건): raw 비교는 다른 폴더(같은 폴더면 ema 결과를 재개·.done 재사용)
exec 7>"results/.${S2}_chain.lock"; flock -n 7 || die "이 스크립트가 이미 실행 중"
check_gpu 0
# 수정(2026-11-02, 독립 검토 2건): EPDMS 채점 환경은 scripts/navsim/navsim_env.sh(하위 셸에서만 source — 학습 셸의 PATH·CUDA 를 바꾸지 않게).
#   시작 즉시: navsim python·devkit·지도·지표 캐시 목록이 있는지 확인(며칠 학습 뒤 채점에서 멈추지 않게; 캐시는 절대 새로 만들지 않는다).
NAVSIM_ENV_SH=scripts/navsim/navsim_env.sh
( source $NAVSIM_ENV_SH
  [ -x "$NAVSIM_PY" ] && [ -d "$NAVSIM_DEVKIT_ROOT" ] && [ -d "$NUPLAN_MAPS_ROOT" ] && [ -d "$OPENSCENE_DATA_ROOT" ] \
      && ls "$NAVSIM_METRIC_CACHE"/metadata/*.csv >/dev/null 2>&1 ) || die "NAVSIM 채점 환경 확인 실패($NAVSIM_ENV_SH: python·devkit·지도·openscene·지표 캐시 metadata)"
[ -f "$INFOS" ] || die "navtest infos 없음: $INFOS"

cfg_val() {  # $1 config, $2 파이썬 식(c = Config) — custom_imports 없이 값만 읽는다
    $PY - "$1" "$2" <<'PYEOF'
import sys
from mmcv import Config
c = Config.fromfile(sys.argv[1], import_custom_modules=False)
print(eval(sys.argv[2]))
PYEOF
}

wait_cache() {
    local last
    while : ; do
        if [ -f "$CHAIN_LOG" ]; then
            # 수정(2026-11-02, 독립 검토 2건): 체인 die 줄("[시각] [중단] ...")만 중단으로 본다 — 일반 로그 줄 안의 "[중단]" 글자에 반응하지 않게 줄 머리에 고정
            last=$(grep -E "^\[[^]]+\] (=====|\[중단\])" "$CHAIN_LOG" | tail -1)
            case "$last" in
                *"===== NAVSIM 교사 체인 완료"*) [ -d "$CACHE/_index" ] || die "체인 완료인데 $CACHE/_index 가 없다"
                                               log "교사 캐시 준비됨: $last"; return 0 ;;
                *"[중단]"*) die "NAVSIM 교사 체인이 중단돼 있다: $last — 체인 재기동·완료 후 이 스크립트를 다시 실행" ;;
            esac
        fi
        log "교사 캐시 대기(체인 미완료: ${last:-로그 없음}) → 30분 뒤 다시 확인"; sleep 1800
    done
}

wait_gpu_free() {
    local n
    while : ; do
        n=$(nvidia-smi -i $GPU --query-compute-apps=pid --format=csv,noheader) || die "nvidia-smi 실패"
        [ -z "$n" ] && return 0
        log "GPU$GPU 사용 중(PID $(echo $n | tr '\n' ' ')) → 10분 뒤 다시 확인"; sleep 600
    done
}

train_stage() {  # $1 config, $2 run 이름, $3 max_iters, [나머지 = run_train 추가 인자]
    local cfg=$1 run=$2 mi=$3 wd=results/$2; shift 3
    if [ -f "$wd/iter_$mi.pth" ] && [ -f "$wd/ema_iter_$mi.pth" ]; then log "$run 학습 이미 완료 — 건너뜀"; return 0; fi
    wait_gpu_free
    run_train "$cfg" "$wd" "$@" || die "$run 학습 실패"
    [ -f "$wd/iter_$mi.pth" ] && [ -f "$wd/ema_iter_$mi.pth" ] || die "$run: iter_$mi.pth / ema_iter_$mi.pth 가 없다"
}

infer_one() {  # $1 test config, $2 ckpt, $3 출력 폴더, $4 epdms(1/0)
    local tcfg=$1 ck=$2 out=$3 ep=$4
    if [ ! -f "$out/.infer_done" ]; then
        wait_gpu_free
        run_eval "$tcfg" "$ck" "$out" || die "$out 추론 실패"
        [ -f "$out/navsim_pred.pkl" ] || die "$out/navsim_pred.pkl 이 없다"
        touch "$out/.infer_done"
    fi
    if [ "$ep" = 1 ] && [ ! -f "$out/.epdms_done" ]; then
        log "EPDMS 채점(워커 8, $NAVSIM_ENV_SH) → $out/epdms"
        # 수정(2026-11-02, 독립 검토 2건): 이전: PATH="$NAVSIM_PY_ENV:$PATH" bash tools/navsim/run_navsim_eval.sh ... (워커 상한 없음)
        ( source $NAVSIM_ENV_SH && bash tools/navsim/run_navsim_eval_cpu8.sh "$out/navsim_pred.pkl" "$out/epdms" "$INFOS" ) || die "$out EPDMS 채점 실패"
        touch "$out/.epdms_done"
    fi
}

ema_convert() {  # $1 학습 config, $2 run, $3 iter — 수정(2026-11-02, 독립 검토 2건): EMA 변환(CPU)을 평가와 분리(평가 실패가 2단계를 막지 않게)
    local cfg=$1 run=$2 mi=$3 wd=results/$2
    [ -f "$wd/iter_${mi}_ema.pth" ] || CUDA_VISIBLE_DEVICES="" $PY tools/ema_to_ckpt.py "$wd" $mi --config "$cfg" || die "$run EMA 변환 실패"
    [ -f "$wd/iter_${mi}_ema.pth" ] || die "$run: iter_${mi}_ema.pth 가 없다"
}

infer_both() {  # $1 test config, $2 학습 config, $3 run, $4 iter, $5 epdms(1/0)
    local tcfg=$1 cfg=$2 run=$3 mi=$4 ep=$5 wd=results/$3
    infer_one "$tcfg" "$wd/iter_$mi.pth" "evaluation/$run" "$ep"
    ema_convert "$cfg" "$run" "$mi"
    infer_one "$tcfg" "$wd/iter_${mi}_ema.pth" "evaluation/${run}_ema" "$ep"
    log "$run 추론 완료: evaluation/$run, evaluation/${run}_ema"
}

M1=$(cfg_val $C/stage1/train.py "c.runner.max_iters") || die "1단계 config 읽기 실패"
M2=$(cfg_val $C/stage2/train.py "c.runner.max_iters") || die "2단계 config 읽기 실패"
LF=$(cfg_val $C/stage2/train.py "c.load_from") || die "2단계 load_from 읽기 실패"
log "=== NAVSIM v2 교사 학생 일괄 실행 시작 (GPU$GPU, 1단계 max_iters $M1, 2단계 max_iters $M2, S2_INIT=$S2_INIT) ==="

# 수정(2026-11-01): 사용자 결정 — 2단계 시작 = 1단계 EMA. 며칠 학습 뒤가 아니라 시작 즉시 config load_from 과 1단계 마지막 iter 를 대조한다.
if [ "$S2_INIT" = ema ] && [ "${LF#./}" != "results/$S1/iter_${M1}_ema.pth" ]; then
    die "2단계 config load_from($LF) != results/$S1/iter_${M1}_ema.pth(1단계 max_iters $M1 의 EMA 변환본) — config 의 1단계 iter 숫자 확인"
fi
# 수정(2026-11-02, 독립 검토 2건): 정적 검사라 시작 직후에(이전: 1단계가 끝난 뒤)
FA=$(cfg_val $C/stage2/train.py "c.model.head.onedecoder_head.plan_diffusion.get('forward_axis', 1)") || die "2단계 forward_axis 읽기 실패"
[ "$FA" = 0 ] || die "NAVSIM 2단계 config 의 plan_diffusion.forward_axis=$FA (NAVSIM 계획 좌표는 +x 전진 → 0 이어야 한다)"
wait_cache
train_stage $C/stage1/train.py "$S1" "$M1"
ema_convert $C/stage1/train.py "$S1" "$M1"  # 수정(2026-11-02, 독립 검토 2건): 1단계 추론은 2단계 학습 뒤로

# 수정(2026-11-01): 사용자 지시 — 전진축 문제 해결(plan_diffusion_map.py forward_axis, NAVSIM config forward_axis=0) → NAVSIM_S2_ALLOW 막음 삭제.
#   이전: [ "${NAVSIM_S2_ALLOW:-0}" = 1 ] || die "NAVSIM 2단계는 막혀 있다(...)". 대신 config 가 실제로 forward_axis=0 인지 확인한다.
#   수정(2026-11-02, 독립 검토 2건): forward_axis 검사는 시작 직후로 옮겼다(위).
# 수정(2026-11-01): 사용자 결정 — 2단계 시작 = 1단계 EMA(기본). config load_from 이 1단계 마지막 iter 의 EMA 변환본과 같은지 확인한다
#   (1단계 평가 단계에서 tools/ema_to_ckpt.py --config 로 이미 만든 파일). raw 는 1단계 원 가중치로 덮어쓴다(비교용).
S2_ARGS=()
if [ "$S2_INIT" = ema ]; then
    [ "${LF#./}" = "results/$S1/iter_${M1}_ema.pth" ] || die "2단계 config load_from($LF)이 1단계 마지막 EMA(results/$S1/iter_${M1}_ema.pth)가 아니다 — config 의 1단계 iter 숫자 확인"
    [ -f "$LF" ] || die "1단계 EMA 가중치 없음: $LF"
else
    [ -f "results/$S1/iter_$M1.pth" ] || die "1단계 원 가중치 없음: results/$S1/iter_$M1.pth"
    S2_ARGS=(--cfg-options "load_from=./results/$S1/iter_$M1.pth")
fi
train_stage $C/stage2/train.py "$S2" "$M2" "${S2_ARGS[@]}"
infer_both $C/stage1/test.py $C/stage1/train.py "$S1" "$M1" 0  # 수정(2026-11-02, 독립 검토 2건): 2단계 학습 뒤에 1단계 추론
infer_both $C/stage2/test.py $C/stage2/train.py "$S2" "$M2" 1
log "=== 완료: evaluation/{$S2,${S2}_ema}/epdms ==="
