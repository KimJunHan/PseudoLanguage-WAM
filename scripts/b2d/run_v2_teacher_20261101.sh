#!/bin/bash
# 수정(2026-11-01): D-3 준비(사용자 지시) — B2D LaQ v2 학생(교사 캐시 7 폴더) 1단계 → 2단계 → 개방루프 평가 일괄 실행(GPU2).
#   모델: scripts/nuscenes/run_v2_teacher_s2_e3_20261031.sh 와 같은 틀(잠금·끝난 단계 건너뛰기·GPU 빌 때까지 대기·실패 시 정지).
#   0) 교사 캐시 대기: B2D 교사 체인(scripts/vla_teacher/chain_b2d_teacher_after_qa.sh, GPU2)이 끝나야 한다 —
#      체인 로그 마지막 "===== B2D 교사 체인 완료" + data/bench2drive/laq_cache/_index 확인. 체인이 [중단] 으로 끝나 있으면 멈춘다.
#   1) 1단계 학습  configs/b2d/v2_teacher/stage1/train.py → results/$S1 (EMA 함께 저장, EMASidecarHook)
#   2) 1단계 평가(det·map, 개방루프): 원 가중치 → evaluation/${S1}_openloop, EMA(tools/ema_to_ckpt.py --config) → evaluation/${S1}_ema_openloop
#   3) 2단계 학습  configs/b2d/v2_teacher/stage2/train.py → results/$S2 (논문 값: eff 32, wd 0.01; EMA 함께 저장)
#      초기 가중치: 기본 = config 의 load_from(1단계 원 가중치 latest.pth). S2_INIT=ema 이면 1단계 EMA 가중치(nuScenes 최종 레시피와 같음).
#      수정(2026-11-01): 사용자 결정(D안) — 1단계 12 에폭 + 2단계 6 에폭(논문 "주행 스타일 헤드 없이 12 + 켜고 6" 중 우리 1단계에는 그 헤드가 없음),
#        2단계 시작 = 1단계 EMA. 기본 S2_INIT=ema(config load_from = results/$S1/iter_<1단계 max_iters>_ema.pth, 1단계 평가에서 만든 변환본),
#        S2_INIT=raw 이면 1단계 원 가중치(iter_<M1>.pth). 위 "기본 = 원 가중치" 서술은 이전 값. 마지막 iter 파일 이름은 config 의 max_iters 에서 읽는다
#        (1단계 1,408,512, 2단계 704,256 → results/$S2/{iter,ema_iter}_704256.pth, iter_704256_ema.pth).
#        E3 task_specific_ffn_norm·계획/자차 lr ×10 은 넣지 않는다(미승인). 폐쇄루프 평가도 넣지 않는다.
#   4) 2단계 평가(계획 L2·충돌, 개방루프): 원 / EMA 각각 → evaluation/${S2}_openloop, evaluation/${S2}_ema_openloop
#   폐쇄루프(Driving Score)는 이 스크립트에 넣지 않는다(CARLA — scripts/b2d/closedloop_eval.sh, 별도 결정).
#   한 단계라도 실패하면 멈춘다(뒤 단계로 건너뛰지 않음). 끝난 단계(산출 파일 + .done 표시)는 재실행 시 다시 하지 않는다.
#   # 수정(2026-11-02, 독립 검토 2건): 순서 = 1단계 학습 → EMA 변환 → 2단계 학습 → 1단계 평가 → 2단계 평가(1단계 평가 실패·대기로 GPU2 가 비지 않게).
#     보고 가중치 = EMA(결과 보기 전에 정함 — nuScenes 와 같은 규칙, 원 가중치는 함께 보고). 원·EMA 중 val 로 고르지 않는다.
#     먼저 source /home1/irteam/data-vol1/hipad_env.sh (빠뜨리면 cv2 libGL 오류로 config 읽기에서 멈춤).
#   사용: setsid nohup bash scripts/b2d/run_v2_teacher_20261101.sh > results/cloud_gpu2_b2d_v2_teacher.log 2>&1 < /dev/null &
#   ⚠ 실질 학습 기동은 사용자 승인 사항. 2단계 에폭 구성 = D안(1단계 12 + 2단계 6, 2026-11-01 결정; 이전 "결정 대기" 문구 대체).
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
set -e
export CUDA_VISIBLE_DEVICES=2
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
GPU=2
C=configs/b2d/v2_teacher
S1=hipad_b2d_laq_v2_teacher_stage1
S2=hipad_b2d_laq_v2_teacher_stage2
CHAIN_LOG=results/vla_teacher/b2d/b2d_teacher_chain.log
CACHE=data/bench2drive/laq_cache
S2_INIT=${S2_INIT:-ema}   # 수정(2026-11-01): 사용자 결정 — 기본 ema(1단계 EMA 로 2단계 시작). ema | raw(1단계 원 가중치 iter_<M1>.pth)  #이전 기본 config(원 가중치)
case "$S2_INIT" in ema|raw) ;; *) echo "S2_INIT=$S2_INIT (ema 또는 raw)"; exit 1;; esac  # 수정(2026-11-01): config → raw(config load_from 이 이제 EMA)
[ "$S2_INIT" = raw ] && S2=${S2}_s1raw  # 수정(2026-11-02, 독립 검토 2건): raw 비교는 다른 폴더(같은 폴더면 ema 결과를 재개·.done 재사용)
exec 7>"results/.${S2}_chain.lock"; flock -n 7 || die "이 스크립트가 이미 실행 중"
check_gpu 0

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
                *"===== B2D 교사 체인 완료"*) [ -d "$CACHE/_index" ] || die "체인 완료인데 $CACHE/_index 가 없다"
                                            log "교사 캐시 준비됨: $last"; return 0 ;;
                *"[중단]"*) die "B2D 교사 체인이 중단돼 있다: $last — 체인 재기동·완료 후 이 스크립트를 다시 실행" ;;
            esac
        fi
        log "교사 캐시 대기(체인 미완료: ${last:-로그 없음}) → 30분 뒤 다시 확인"; sleep 1800
    done
}

wait_gpu_free() {  # GPU$GPU 에 다른 계산 프로세스가 없을 때까지(교사 체인·평가 등과 겹침 방지)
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

ema_convert() {  # $1 학습 config, $2 run, $3 iter — 수정(2026-11-02, 독립 검토 2건): EMA 변환(CPU)을 평가와 분리(평가 실패가 2단계를 막지 않게)
    local cfg=$1 run=$2 mi=$3 wd=results/$2
    [ -f "$wd/iter_${mi}_ema.pth" ] || CUDA_VISIBLE_DEVICES="" $PY tools/ema_to_ckpt.py "$wd" $mi --config "$cfg" || die "$run EMA 변환 실패"
    [ -f "$wd/iter_${mi}_ema.pth" ] || die "$run: iter_${mi}_ema.pth 가 없다"
}

eval_both() {  # $1 test config, $2 학습 config(EMA 변환 시 비저장 버퍼 확인용), $3 run 이름, $4 iter — 원 가중치·EMA 각각 개방루프 평가
    local tcfg=$1 cfg=$2 run=$3 mi=$4 wd=results/$3
    if [ ! -f "evaluation/${run}_openloop/.done" ]; then
        wait_gpu_free
        run_eval "$tcfg" "$wd/iter_$mi.pth" "evaluation/${run}_openloop" || die "$run 원 가중치 평가 실패"
        touch "evaluation/${run}_openloop/.done"
    fi
    if [ ! -f "evaluation/${run}_ema_openloop/.done" ]; then
        ema_convert "$cfg" "$run" "$mi"
        wait_gpu_free
        run_eval "$tcfg" "$wd/iter_${mi}_ema.pth" "evaluation/${run}_ema_openloop" || die "$run EMA 평가 실패"
        touch "evaluation/${run}_ema_openloop/.done"
    fi
    log "$run 평가 완료: evaluation/${run}_openloop, evaluation/${run}_ema_openloop"
}

M1=$(cfg_val $C/stage1/train.py "c.runner.max_iters") || die "1단계 config 읽기 실패"
M2=$(cfg_val $C/stage2/train.py "c.runner.max_iters") || die "2단계 config 읽기 실패"
LF=$(cfg_val $C/stage2/train.py "c.load_from") || die "2단계 load_from 읽기 실패"
log "=== B2D v2 교사 학생 일괄 실행 시작 (GPU$GPU, 1단계 max_iters $M1, 2단계 max_iters $M2, S2_INIT=$S2_INIT) ==="

# 수정(2026-11-01): 사용자 결정 — 2단계 시작 = 1단계 EMA. 며칠 학습 뒤가 아니라 시작 즉시 config load_from 과 1단계 마지막 iter 를 대조한다.
if [ "$S2_INIT" = ema ] && [ "${LF#./}" != "results/$S1/iter_${M1}_ema.pth" ]; then
    die "2단계 config load_from($LF) != results/$S1/iter_${M1}_ema.pth(1단계 max_iters $M1 의 EMA 변환본) — config 의 1단계 iter 숫자 확인"
fi
wait_cache
train_stage $C/stage1/train.py "$S1" "$M1"
ema_convert $C/stage1/train.py "$S1" "$M1"  # 수정(2026-11-02, 독립 검토 2건): 1단계 평가는 2단계 학습 뒤로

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
eval_both $C/stage1/test.py $C/stage1/train.py "$S1" "$M1"  # 수정(2026-11-02, 독립 검토 2건): 2단계 학습 뒤에 1단계 평가
eval_both $C/stage2/test.py $C/stage2/train.py "$S2" "$M2"
log "=== 완료: evaluation/{${S1},${S1}_ema,${S2},${S2}_ema}_openloop ==="
