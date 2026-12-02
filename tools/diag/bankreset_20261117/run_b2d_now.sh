#!/bin/bash
# 수정(2026-11-17): 새 파일 — 사용자 요청(GPU 사용률↑): B2D 개방루프 reset on/off 를 navtest 추론과 병행해 지금 GPU3 에서 실행.
#   run_all.sh(실행 중, 무수정)의 B2D 단계는 run_one.sh 가 <out>/.done 이 있으면 건너뛰므로 여기서 끝나면 자동으로 생략된다.
#   프로토콜·출력 폴더는 run_all.sh 와 같다(워커 4+4; navtest 8+8 과 합쳐 24).
source /home1/irteam/data-vol1/hipad_env.sh
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
D=evaluation/diag_bankreset_20261117
BT=configs/b2d/v2_teacher/stage2/test_e3_nuim.py
BCK=$D/ckpt/b2d_stage2_iter_88032_ema.pth
b2d_one() { bash tools/diag/bankreset_20261117/run_one.sh 3 $BT $BCK $D/b2d_s2it88032_reset$1 $1 data.workers_per_gpu=4 --out $D/b2d_s2it88032_reset$1/results.pkl && echo "[$(date)] B2D reset=$1 완료" || echo "[$(date)] B2D reset=$1 실패"; }
echo "[$(date)] B2D 시작(GPU3)"
b2d_one True & b2d_one False & wait
echo "[$(date)] === B2D 완료 ==="
