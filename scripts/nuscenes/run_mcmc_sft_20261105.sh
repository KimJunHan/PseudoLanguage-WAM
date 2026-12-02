#!/bin/bash
# 수정(2026-11-05): 사용자 지시 "MCMC SFT 확인한대로 진행" — 3단계 계획 SFT 군 (b)(c)(d) 학습·평가(GPU1). 설계 docs/mcmc_sft_plan_design.md v2.
#   ※ 독립 검토 2회 뒤에 사용자가 직접 실행한다(이 스크립트를 만든 에이전트는 실행하지 않음).
#   군: b = GT-SFT(sft_gt.py), c = MCMC-SFT(sft_mcmc.py), d = C 안 무작위(sft_randc.py). (a) = 기반 그대로 = evaluation/${BASE}_ema(이미 있음).
#   순서(기본) RUNS="c:0 b:0 d:0 c:1 b:1" — 군:시드. 각 실행: 학습 7,032 iter(2 에폭) → EMA 체크포인트 변환 → val 평가(EMA) → 계획 평가.
#   EVAL_RAW=1 이면 원 가중치도 평가. 실패하면 멈추고, 끝난 단계는 재실행 때 건너뛴다.
#   사용: setsid nohup bash scripts/nuscenes/run_mcmc_sft_20261105.sh > results/cloud_gpu1_mcmc_sft.log 2>&1 &
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
set -e
export CUDA_VISIBLE_DEVICES=1
C=configs/nuscenes/v2_teacher/stage2
SC=$C/mcmc_sft
BASE=hipad_nusc_laq_v2_teacher_stage2_e3_nuim
MAXIT=7032
RUNS=${RUNS:-"c:0 b:0 d:0 c:1 b:1"}
EVAL_RAW=${EVAL_RAW:-0}
exec 7>"results/.mcmc_sft_chain.lock"; flock -n 7 || die "이 스크립트가 이미 실행 중"
check_gpu 0
[ -f "results/$BASE/iter_35160_ema.pth" ] || die "기반 체크포인트 없음: results/$BASE/iter_35160_ema.pth"
# 수정(2026-11-05): 사용자 결정 "속도 구간별 Σ" — v2.2 정답 폴더         
for f in results/mcmc_sft/nuim_e3_ema_v22/targets_mcmc.npz results/mcmc_sft/nuim_e3_ema_v22/targets_randc.npz; do
    [ -f "$f" ] || die "정답 파일 없음: $f (tools/mcmc_sft/gen_mcmc_targets.py)"
done
$PY tools/mcmc_sft/check_sft_configs.py configs > /dev/null || die "SFT config 검사 실패"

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
