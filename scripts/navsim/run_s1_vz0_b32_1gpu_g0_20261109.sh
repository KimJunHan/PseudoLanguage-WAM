#!/bin/bash
# 수정(2026-11-09): 사용자 결정 "학습 하나 더 올리자" — NAVSIM 1단계 z 속도 수정 레시피(정답 필터 + VZ 0 고정, 체크포인팅 끔 + 배치 32 × 누적 2)
#   본 학습을 GPU0(공용) 한 장에서 미리 시작. 11-10 검증 결과(z 속도 0 고정 검증 2개)가 나쁘면 PGID 로 멈춘다. 비분산(포트 없음), --no-validate.
R=/home1/irteam/data-vol1/src/HiP-AD_refactor; RN=hipad_navsim_laq_v2_teacher_stage1_e3_nuim_gtfilt_vz0_b32_1gpu; W=$R/results/$RN
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1; cd $R; mkdir -p $W
export HIPAD_ALLOW_GPU0=1 PYTHONPATH=.   # scripts/common.sh 와 같이(tools.navsim_v2_teacher_register import)
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 setsid python tools/train.py configs/navsim/v2_teacher/stage1/train_e3_nuim_gtfilt_vz0_b32_1gpu.py \
  --no-validate --work-dir $W --seed 0 ${RESUME:+--resume-from $RESUME} > $W/stdout.log 2>&1 < /dev/null &
P=$!; echo $P > $W/train.pgid; echo "$(date '+%F %T') start GPU0 PGID $P" >> $W/launcher.log
while kill -0 $P 2>/dev/null; do sleep 60; done; echo "$(date "+%F %T") train 프로세스 종료" >> $W/launcher.log
