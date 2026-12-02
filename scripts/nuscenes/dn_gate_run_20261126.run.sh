#!/bin/bash
# 수정(2026-11-26): 사용자 지시 "DN 관문" — 본 관문 실행기(GPU0 단독). 설계·판정 규칙 docs/nusc_dn_gate_20261126.md(측정 전 고정).
#   시드마다: 두 갈래(DN 끔/켬) 학습을 GPU0 에서 동시에 → 끝나면 빼낸 train 부분집합(175 장면) 추론(차례로, GPU0) → 평가(CPU, 뒤에서 병렬)
#   → 모든 평가가 끝나면 tools/nusc_dn_gate_decide.py 판정. 실패하면 그 자리에서 멈춘다(재시도·건너뛰기 없음, 원인 확인 뒤 수동 재개).
#   중지: touch results/nusc_dn_gate_20261126/STOP (다음 단계 들어가기 전에 확인)
#   B2D 폐쇄루프 보호: 단계마다 fold A/B 로그에 VK_ERROR_DEVICE_LOST 가 새로 나타나면 즉시 멈춘다(main 지시).
set -u
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source /home1/irteam/data-vol1/hipad_env.sh
export CUDA_VISIBLE_DEVICES=0 HIPAD_ALLOW_GPU0=1 PYTHONPATH=.
ROOT=results/nusc_dn_gate_20261126
CFGD=configs/nuscenes/v2_teacher/stage1/dn_gate
TEST_CFG=configs/nuscenes/v2_teacher/stage1/test_e0_ddp4.py
SEEDS=${SEEDS:-"0 1"}
FOLDLOGS="results/b2d_closedloop_220_20261124/foldA_resume_20261126.log results/b2d_closedloop_220_20261124/foldB.log evaluation/b2d_grpo_full_s0_b2d220_foldA evaluation/b2d_grpo_full_s0_b2d220_foldB"
log() { echo "[$(date '+%F %T')] $*" | tee -a $ROOT/run.log; }
devlost() { grep -rl --include="*.log" "VK_ERROR_DEVICE_LOST" $FOLDLOGS 2>/dev/null | wc -l; }
DL0=$(devlost)
guard() {
  [ -f $ROOT/STOP ] && { log "STOP 파일 → 중지"; exit 3; }
  local n; n=$(devlost)
  [ "$n" -gt "$DL0" ] && { log "B2D 로그에 새 VK_ERROR_DEVICE_LOST($DL0→$n) → 중지(GPU0 작업 정리)"; pkill -P $$; exit 4; }
  return 0
}
log "관문 시작 SEEDS=[$SEEDS] (DEVICE_LOST 기준 파일 수 $DL0)"
EVAL_PIDS=""
for s in $SEEDS; do
  guard
  declare -A TP=()
  for arm in off on; do
    wd=$ROOT/train_${arm}_s$s
    mkdir -p $wd
    [ -f $wd/DONE ] && { log "학습 $arm s$s 이미 끝"; continue; }
    log "학습 $arm s$s 시작 → $wd"
    python tools/train.py $CFGD/arm_$arm.py --no-validate --work-dir $wd --seed $s > $wd/stdout.log 2>&1 &
    TP[$arm]=$!
  done
  for arm in "${!TP[@]}"; do
    while kill -0 ${TP[$arm]} 2>/dev/null; do sleep 60; guard; done
    wait ${TP[$arm]}; rc=$?
    wd=$ROOT/train_${arm}_s$s
    if [ $rc -ne 0 ]; then log "학습 $arm s$s 실패 rc=$rc (로그 $wd/stdout.log) → 중지"; pkill -P $$; exit 1; fi
    touch $wd/DONE; log "학습 $arm s$s 끝"
  done
  unset TP
  for arm in off on; do
    guard
    wd=$ROOT/train_${arm}_s$s
    ck=$(ls $wd/iter_*.pth | sort -V | tail -1)
    out=$ROOT/eval_${arm}_s$s
    log "추론 $arm s$s ($ck) → $out"
    HIPAD_DAF_DETERMINISTIC=1 python tools/nusc_trainsub_eval.py infer $TEST_CFG $ck --out $out > $ROOT/infer_${arm}_s$s.log 2>&1 \
      || { log "추론 $arm s$s 실패 → 중지"; exit 1; }
    log "평가(CPU) $arm s$s 시작"
    ( CUDA_VISIBLE_DEVICES="" python tools/nusc_trainsub_eval.py eval --out $out > $ROOT/evalcpu_${arm}_s$s.log 2>&1 \
        && echo ok > $out/EVAL_DONE || echo fail > $out/EVAL_FAIL ) &
    EVAL_PIDS="$EVAL_PIDS $!"
  done
done
log "학습·추론 끝, CPU 평가 대기"
wait $EVAL_PIDS
for s in $SEEDS; do for arm in off on; do
  [ -f $ROOT/eval_${arm}_s$s/EVAL_DONE ] || { log "평가 $arm s$s 실패(로그 $ROOT/evalcpu_${arm}_s$s.log) → 판정 안 함"; exit 1; }
done; done
python tools/nusc_dn_gate_decide.py 2>&1 | tee -a $ROOT/run.log
log "관문 끝"
