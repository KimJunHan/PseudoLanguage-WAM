#!/bin/bash
# 수정(2026-11-05): 사용자 결정 "C 에 후진 금지" — run_mcmc_sft_20261105.sh 의 사본(원본은 b:0 체인 PID 882936 이 실행 중이라 수정하지 않음).
#   다른 점: (1) 정답 폴더를 TARGET_DIR 로 받는다(기본 results/mcmc_sft/nuim_e3_ema_v23 — config (c)(d) 와 같아야 하며 검사한다).
#   (2) 시작 전에 results/.mcmc_sft_chain.lock 이 풀릴 때까지(= 원본 체인 종료) 기다린 뒤 같은 잠금을 잡는다.
#   (3) 기본 RUNS="c:0 d:0 c:1 b:1" (b:0 은 원본 체인이 수행).
#   학습·평가 절차는 원본과 같다(학습 7,032 iter → EMA 변환 → val 평가(EMA) → 계획 평가; EVAL_RAW=1 이면 원 가중치도).
#   ※ 독립 검토 뒤 사용자가 직접 실행:
#   setsid nohup bash scripts/nuscenes/run_mcmc_sft_v23_20261105.sh > results/cloud_gpu1_mcmc_sft_v23.log 2>&1 &
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
set -e
export CUDA_VISIBLE_DEVICES=1
C=configs/nuscenes/v2_teacher/stage2
SC=$C/mcmc_sft
BASE=hipad_nusc_laq_v2_teacher_stage2_e3_nuim
MAXIT=7032
RUNS=${RUNS:-"c:0 d:0 c:1 b:1"}
TARGET_DIR=${TARGET_DIR:-results/mcmc_sft/nuim_e3_ema_v23}
EVAL_RAW=${EVAL_RAW:-0}
exec 7>"results/.mcmc_sft_chain.lock"
log "results/.mcmc_sft_chain.lock 대기(원본 체인 종료까지)"
flock 7 || die "잠금 실패"
log "잠금 획득"
check_gpu 0
[ -f "results/$BASE/iter_35160_ema.pth" ] || die "기반 체크포인트 없음: results/$BASE/iter_35160_ema.pth"
for f in "$TARGET_DIR/targets_mcmc.npz" "$TARGET_DIR/targets_randc.npz"; do
    [ -f "$f" ] || die "정답 파일 없음: $f (tools/mcmc_sft/gen_mcmc_targets.py)"
done
$PY tools/mcmc_sft/check_sft_configs.py configs > /dev/null || die "SFT config 검사 실패"
for k in mcmc randc; do  # config (c)(d) 정답 경로가 TARGET_DIR 와 같은지
    got=$($PY -c "from mmcv import Config; print(Config.fromfile('$C/mcmc_sft/sft_$k.py').data.train.plan_sft_target_file)" 2>/dev/null | tail -1)
    [ "$got" = "$TARGET_DIR/targets_$k.npz" ] || die "sft_$k.py 정답 경로 $got != $TARGET_DIR/targets_$k.npz"
done

wait_gpu_free() {
    local n
    while : ; do
        n=$(nvidia-smi -i 1 --query-compute-apps=pid --format=csv,noheader) || die "nvidia-smi 실패"
        [ -z "$n" ] && return 0
        log "GPU1 사용 중(PID $(echo $n | tr '\n' ' ')) → 10분 뒤 다시 확인"; sleep 600
    done
}

declare -A CFG=([b]=sft_gt [c]=sft_mcmc [d]=sft_randc)
for r in $RUNS; do
    arm=${r%%:*}; seed=${r##*:}
    cfg=$SC/${CFG[$arm]}.py
    [ -f "$cfg" ] || die "config 없음: $cfg"
    name=hipad_nusc_laq_v2_teacher_stage3_${CFG[$arm]}_s$seed
    wd=results/$name
    log "=== 군 $arm(${CFG[$arm]}) 시드 $seed → $wd ==="
    if [ -f "$wd/iter_$MAXIT.pth" ] && [ -f "$wd/ema_iter_$MAXIT.pth" ]; then log "학습 이미 완료 — 건너뜀"; else
        wait_gpu_free
        run_train "$cfg" "$wd" --seed "$seed" || die "학습 실패: $wd"
        [ -f "$wd/iter_$MAXIT.pth" ] && [ -f "$wd/ema_iter_$MAXIT.pth" ] || die "iter_$MAXIT.pth / ema_iter_$MAXIT.pth 없음"
    fi
    [ -f "$wd/iter_${MAXIT}_ema.pth" ] || CUDA_VISIBLE_DEVICES="" $PY tools/ema_to_ckpt.py "$wd" $MAXIT --config "$cfg" || die "EMA 변환 실패"
    if [ ! -f "evaluation/${name}_ema/planning_nusc.json" ]; then
        wait_gpu_free
        run_eval $C/test_e3_nuim.py "$wd/iter_${MAXIT}_ema.pth" "evaluation/${name}_ema" || die "EMA 평가 실패"
        $PY tools/eval_nusc_planning.py $C/test_e3_nuim.py "evaluation/${name}_ema/results.pkl" --out "evaluation/${name}_ema/planning_nusc.json" || die "EMA 계획 평가 실패"
    fi
    if [ "$EVAL_RAW" = 1 ] && [ ! -f "evaluation/$name/planning_nusc.json" ]; then
        wait_gpu_free
        run_eval $C/test_e3_nuim.py "$wd/iter_$MAXIT.pth" "evaluation/$name" || die "원 가중치 평가 실패"
        $PY tools/eval_nusc_planning.py $C/test_e3_nuim.py "evaluation/$name/results.pkl" --out "evaluation/$name/planning_nusc.json" || die "원 가중치 계획 평가 실패"
    fi
done
log "=== 완료 ==="
