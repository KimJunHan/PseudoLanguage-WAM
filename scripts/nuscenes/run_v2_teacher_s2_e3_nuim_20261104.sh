#!/bin/bash
# 수정(2026-11-04): 사용자 지시 "GPU 1 에서 nuImages 2단계 E3를 시작하자. MCMC SFT 기반 모델도 이 결과로 바꾸자."
#   1) 2단계 학습 configs/nuscenes/v2_teacher/stage2/train_e3_nuim.py → results/$S2 (EMA 함께 저장)
#   2) 원 가중치·EMA 평가 + 계획 평가 → evaluation/$S2, evaluation/${S2}_ema (run_v2_teacher_s2_e3_20261031.sh 와 같은 절차)
#   3) MCMC SFT 생성용 train 덤프(EMA 가중치) → results/${S2}_ema_plan_scorer/dump_train (Hydra 는 nuScenes 에서 제외 결정 → 덤프만)
#   실패하면 멈추고, 끝난 단계는 재실행 때 건너뛴다.
#   사용: setsid nohup bash scripts/nuscenes/run_v2_teacher_s2_e3_nuim_20261104.sh > results/cloud_gpu1_s2_e3_nuim.log 2>&1 &
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
set -e
export CUDA_VISIBLE_DEVICES=1
C=configs/nuscenes/v2_teacher/stage2
S1W=results/hipad_nusc_laq_v2_teacher_stage1_e3_nuim_ddp4
S2=hipad_nusc_laq_v2_teacher_stage2_e3_nuim
MAXIT=35160
exec 7>"results/.${S2}_chain.lock"; flock -n 7 || die "이 스크립트가 이미 실행 중"
check_gpu 0
[ -f "$S1W/iter_43900_ema.pth" ] || die "1단계 EMA 가중치 없음: $S1W/iter_43900_ema.pth"

wait_gpu_free() {
    local n
    while : ; do
        n=$(nvidia-smi -i 1 --query-compute-apps=pid --format=csv,noheader) || die "nvidia-smi 실패"
        [ -z "$n" ] && return 0
        log "GPU1 사용 중(PID $(echo $n | tr '\n' ' ')) → 10분 뒤 다시 확인"; sleep 600
    done
}

log "=== nuImages 2단계 E3 시작 (1단계 $S1W/iter_43900_ema.pth) ==="
wd=results/$S2
if [ -f "$wd/iter_$MAXIT.pth" ] && [ -f "$wd/ema_iter_$MAXIT.pth" ]; then log "학습 이미 완료 — 건너뜀"; else
    wait_gpu_free
    run_train $C/train_e3_nuim.py "$wd" || die "학습 실패"
    [ -f "$wd/iter_$MAXIT.pth" ] && [ -f "$wd/ema_iter_$MAXIT.pth" ] || die "iter_$MAXIT.pth / ema_iter_$MAXIT.pth 없음"
fi

wait_gpu_free
if [ ! -f "evaluation/$S2/planning_nusc.json" ]; then
    run_eval $C/test_e3_nuim.py "$wd/iter_$MAXIT.pth" "evaluation/$S2" || die "원 가중치 평가 실패"
    $PY tools/eval_nusc_planning.py $C/test_e3_nuim.py "evaluation/$S2/results.pkl" --out "evaluation/$S2/planning_nusc.json" || die "원 가중치 계획 평가 실패"
fi
if [ ! -f "evaluation/${S2}_ema/planning_nusc.json" ]; then
    [ -f "$wd/iter_${MAXIT}_ema.pth" ] || CUDA_VISIBLE_DEVICES="" $PY tools/ema_to_ckpt.py "$wd" $MAXIT --config $C/train_e3_nuim.py || die "EMA 변환 실패"
    run_eval $C/test_e3_nuim.py "$wd/iter_${MAXIT}_ema.pth" "evaluation/${S2}_ema" || die "EMA 평가 실패"
    $PY tools/eval_nusc_planning.py $C/test_e3_nuim.py "evaluation/${S2}_ema/results.pkl" --out "evaluation/${S2}_ema/planning_nusc.json" || die "EMA 계획 평가 실패"
fi
log "평가 완료: evaluation/$S2, evaluation/${S2}_ema"

if [ ! -f "results/${S2}_ema_plan_scorer/dump_train/.done" ] && [ -z "$(ls results/${S2}_ema_plan_scorer/dump_train 2>/dev/null)" ]; then
    log "MCMC SFT 용 train 덤프(EMA)"
    wait_gpu_free
    STAGES=dump_train CFG=$C/test_e3_nuim.py CKPT=$wd/iter_${MAXIT}_ema.pth RESULTS=evaluation/${S2}_ema/results.pkl \
        bash scripts/nuscenes/run_plan_scorer.sh "${S2}_ema" || die "train 덤프 실패"
fi
log "=== 완료 ==="
