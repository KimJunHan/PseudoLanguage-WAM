#!/bin/bash
# 수정(2026-10-31): 사용자 지시 "전체 진행" — 새 1단계(E3 4-GPU 100 에폭, EMA)에서 시작하는 nuScenes 2단계 일괄 실행(GPU1, 1 GPU 8×6 = 종전 2단계와 같은 레시피).
#   1) 본 2단계 학습  configs/nuscenes/v2_teacher/stage2/train_e3.py → results/$S2 (EMA 함께 저장)
#   2) 원 가중치 평가(인지·추적·지도·모션) + 계획 평가 → evaluation/$S2
#   3) EMA 변환(tools/ema_to_ckpt.py) → 평가 + 계획 평가 → evaluation/${S2}_ema
#      최종 보고 가중치 = EMA(2단계 결과를 보기 전에 정함 — 1단계와 같은 규칙). 원 가중치는 함께 보고.
#   4) Hydra 계획 점수(EMA 가중치, 원래 Hydra-MDP 선택 규칙, 가중치는 train 보류 장면에서 선택) → evaluation/${S2}_ema_plan_scorer
#   5) 기여 3 비교 2단계(DiffusionDrive 원래 잡음, train_noise_dd_e3.py) 학습 → 원·EMA 평가 + 계획 평가
#   한 단계라도 실패하면 멈춘다(뒤 단계로 건너뛰지 않음). 같은 출력 폴더가 이미 끝나 있으면 그 단계는 다시 하지 않는다(재실행 시 이어 가기).
#   사용: setsid nohup bash scripts/nuscenes/run_v2_teacher_s2_e3_20261031.sh > results/cloud_gpu1_s2_e3.log 2>&1 &
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
set -e
export CUDA_VISIBLE_DEVICES=1
C=configs/nuscenes/v2_teacher/stage2
S1W=results/hipad_nusc_laq_v2_teacher_stage1_e3_ddp4
S2=hipad_nusc_laq_v2_teacher_stage2_e3
S2D=hipad_nusc_laq_v2_teacher_stage2_noise_dd_e3
MAXIT=35160   # ../../stage2/_base_common.py: 3516 micro-iter/에폭 × 10 에폭
exec 7>"results/.${S2}_chain.lock"; flock -n 7 || die "이 스크립트가 이미 실행 중"
check_gpu 0
[ -f "$S1W/iter_43900_ema.pth" ] || die "1단계 EMA 가중치 없음: $S1W/iter_43900_ema.pth"

wait_gpu_free() {  # GPU1 에 다른 계산 프로세스가 없을 때까지(평가 등 겹침 방지)
    local n
    while : ; do
        n=$(nvidia-smi -i 1 --query-compute-apps=pid --format=csv,noheader) || die "nvidia-smi 실패"
        [ -z "$n" ] && return 0
        log "GPU1 사용 중(PID $(echo $n | tr '\n' ' ')) → 10분 뒤 다시 확인"; sleep 600
    done
}

train_stage2() {  # $1 config, $2 run 이름
    local cfg=$1 run=$2 wd=results/$2
    if [ -f "$wd/iter_$MAXIT.pth" ] && [ -f "$wd/ema_iter_$MAXIT.pth" ]; then log "$run 학습 이미 완료 — 건너뜀"; return 0; fi
    wait_gpu_free
    run_train "$cfg" "$wd" || die "$run 학습 실패"
    [ -f "$wd/iter_$MAXIT.pth" ] && [ -f "$wd/ema_iter_$MAXIT.pth" ] || die "$run: iter_$MAXIT.pth / ema_iter_$MAXIT.pth 가 없다"
}

eval_both() {  # $1 test config, $2 run 이름, $3 학습 config(EMA 변환 시 비저장 버퍼 확인용) — 원 가중치·EMA 각각 평가 + 계획 평가
    local cfg=$1 run=$2 wd=results/$2 tcfg=$3
    wait_gpu_free  # 수정(2026-10-31): 독립 검토 지적 — 평가도 GPU1 이 빈 뒤에(다른 작업과 겹쳐 OOM 방지)
    if [ ! -f "evaluation/$run/planning_nusc.json" ]; then
        run_eval "$cfg" "$wd/iter_$MAXIT.pth" "evaluation/$run" || die "$run 원 가중치 평가 실패"
        $PY tools/eval_nusc_planning.py "$cfg" "evaluation/$run/results.pkl" --out "evaluation/$run/planning_nusc.json" \
            || die "$run 원 가중치 계획 평가 실패"
    fi
    if [ ! -f "evaluation/${run}_ema/planning_nusc.json" ]; then
        [ -f "$wd/iter_${MAXIT}_ema.pth" ] || CUDA_VISIBLE_DEVICES="" $PY tools/ema_to_ckpt.py "$wd" $MAXIT --config "$tcfg" || die "$run EMA 변환 실패"
        run_eval "$cfg" "$wd/iter_${MAXIT}_ema.pth" "evaluation/${run}_ema" || die "$run EMA 평가 실패"
        $PY tools/eval_nusc_planning.py "$cfg" "evaluation/${run}_ema/results.pkl" --out "evaluation/${run}_ema/planning_nusc.json" \
            || die "$run EMA 계획 평가 실패"
    fi
    log "$run 평가 완료: evaluation/$run, evaluation/${run}_ema"
}

log "=== 새 2단계 일괄 실행 시작 (1단계 $S1W/iter_43900_ema.pth) ==="
train_stage2 $C/train_e3.py "$S2"
eval_both $C/test_e3.py "$S2" $C/train_e3.py

if [ ! -f "evaluation/${S2}_ema_plan_scorer/before_after.md" ]; then
    log "Hydra 계획 점수(EMA 가중치)"
    wait_gpu_free
    CFG=$C/test_e3.py CKPT=results/$S2/iter_${MAXIT}_ema.pth RESULTS=evaluation/${S2}_ema/results.pkl \
        bash scripts/nuscenes/run_plan_scorer.sh "${S2}_ema" || die "Hydra 실패"
fi

train_stage2 $C/train_noise_dd_e3.py "$S2D"
eval_both $C/test_noise_dd_e3.py "$S2D" $C/train_noise_dd_e3.py
log "=== 완료: evaluation/{$S2,${S2}_ema,${S2}_ema_plan_scorer,$S2D,${S2D}_ema} ==="
