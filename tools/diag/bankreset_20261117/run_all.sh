#!/bin/bash
# 수정(2026-11-17): 새 파일 — 뱅크 장면 경계 초기화 진단 전체 실행(평가 전용, GPU3 만; 18:05 KST 이전에는 시작하지 않는다).
#   NAVSIM navtest: safe-GRPO full_s0/full_s1 final_ema 를 reset_bank_on_scene_change=False 로 추론(체인 기준선은 True) → EPDMS 채점(CPU 8).
#   B2D 개방루프: 2단계 학습 중간 EMA(iter 88032, 진단 전용 변환본) 를 True/False 각각.
#   두 추론을 GPU3 에 동시에 올린다(dataloader 워커 8+8 / 4+4). 결과: evaluation/diag_bankreset_20261117/*
source /home1/irteam/data-vol1/hipad_env.sh
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
D=evaluation/diag_bankreset_20261117
R=tools/diag/bankreset_20261117/run_one.sh
NT=configs/navsim/v2_teacher/stage2/test_e3_nuim_gtfilt_vz0_b32.py
BT=configs/b2d/v2_teacher/stage2/test_e3_nuim.py
BCK=$D/ckpt/b2d_stage2_iter_88032_ema.pth
INFOS=data/infos/navsim_20261019/navsim_navtest.pkl
log() { echo "[$(date)] $*"; }
START=$(date -d "2026-11-17 18:05:00 KST" +%s)
while [ "$(date +%s)" -lt "$START" ]; do sleep 30; done
log "시작(GPU3)"
for f in "$NT" "$BT" "$BCK" results/grpo_navsim_safe_20261116/runs/full_s0/final_ema.pth results/grpo_navsim_safe_20261116/runs/full_s1/final_ema.pth; do
    [ -f "$f" ] || { log "없음: $f"; exit 1; }
done
navsim_one() {  # $1 s0|s1
    local s=$1 out=$D/navtest_$1_noreset
    bash $R 3 $NT results/grpo_navsim_safe_20261116/runs/full_$s/final_ema.pth $out False || { log "$out 추론 실패"; return 1; }
    [ -f $out/navsim_pred.pkl ] || { log "$out/navsim_pred.pkl 없음"; return 1; }
    log "$out 추론 완료 → EPDMS"
    ( source scripts/navsim/navsim_env.sh && bash tools/navsim/run_navsim_eval_cpu8.sh "$out/navsim_pred.pkl" "$out/epdms" "$INFOS" ) \
        > $out/epdms_run.log 2>&1 && touch $out/.epdms_done || log "$out EPDMS 실패"
    log "$out EPDMS 끝"
}
navsim_one s0 & P0=$!
sleep 120
navsim_one s1 & P1=$!
wait $P0 $P1
log "NAVSIM 끝 → B2D"
b2d_one() { bash $R 3 $BT $BCK $D/b2d_s2it88032_reset$1 $1 data.workers_per_gpu=4 --out $D/b2d_s2it88032_reset$1/results.pkl || log "B2D reset=$1 실패"; }
b2d_one True & Q0=$!
b2d_one False & Q1=$!
wait $Q0 $Q1
log "=== 완료 ==="
