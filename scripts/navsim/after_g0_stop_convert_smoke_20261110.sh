#!/bin/bash
# 수정(2026-11-10): 사용자 결정 "GPU0 학습을 GPU1+3 2장 × 32 로 옮깁니다(짧은 시험 뒤)" — GPU0 정지·매칭 속도 수정 적용(results/.match_speed_applied)을
#   기다렸다가 iter_22582 → DDP2 iter_11291 변환, 이어서 짧은 시험(MODE=smoke)만 실행. 본 학습 시작은 시험 로그 확인 뒤 따로.
R=/home1/irteam/data-vol1/src/HiP-AD_refactor; cd $R; L=$R/results/diag_navsim_ddp2_move_20261110.log
until [ -f results/.match_speed_applied ]; do  # 재기동(14:4x): 실패 기록 검사는 이전 시도 줄을 다시 읽으므로 플래그만 본다
  sleep 30; done
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1; cd $R
python tools/navsim/convert_1gpu_acc2_to_ddp2.py results/hipad_navsim_laq_v2_teacher_stage1_e3_nuim_gtfilt_vz0_b32_1gpu 22582 \
  results/hipad_navsim_laq_v2_teacher_stage1_e3_nuim_ddp2_gtfilt_vz0_b32 >> $L 2>&1 || { echo "$(date '+%F %T') 변환 실패" >> $L; exit 1; }
echo "$(date '+%F %T') 변환 완료, smoke 시작" >> $L
MODE=smoke START=11291 bash scripts/navsim/run_s1_vz0_b32_ddp2_g13_20261110.sh >> $L 2>&1
echo "$(date '+%F %T') smoke 스크립트 종료 rc=$?" >> $L
