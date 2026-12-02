#!/bin/bash
# 수정(2026-11-25): 사용자 지시 "언어 모델 기반 증류 후보 근거 조사" — 새 파일.
#   언어 1단계 EMA 3 개(nuImages 초기값 과업별 FFN 정규화 / ImageNet 초기값 과업별 FFN 정규화 / nuImages 초기값 공유 FFN)를
#   train 부분집합(장면 4 번째마다, 7,034 표본)에서 결정적 추론한다(tools/nusc_trainsub_eval.py infer 그대로). GPU3 전용.
#   실행 중 이 파일을 고치지 말 것(사본으로 실행).
set -u
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source /home1/irteam/data-vol1/hipad_env.sh
export CUDA_VISIBLE_DEVICES=3 HIPAD_DAF_DETERMINISTIC=1 PYTHONPATH=.
OUT=results/lang_distill_study_20261125
LOG=$OUT/trainsub_infer_s1.log
run() {  # 이름 test_cfg ckpt
  if [ -f $OUT/trainsub_s1_$1/results.pkl ]; then echo "[$(date)] $1 이미 있음" >> $LOG; return; fi
  echo "[$(date)] 시작 $1 cfg=$2 ckpt=$3" >> $LOG
  python tools/nusc_trainsub_eval.py infer $2 $3 --out $OUT/trainsub_s1_$1 >> $LOG 2>&1
  echo "[$(date)] 끝 $1 rc=$?" >> $LOG
}
run e3nuim configs/nuscenes/v2_teacher/stage1/test_e3_nuim_ddp4.py results/hipad_nusc_laq_v2_teacher_stage1_e3_nuim_ddp4/iter_43900_ema.pth
run e3in   configs/nuscenes/v2_teacher/stage1/test_e3_ddp4.py      results/hipad_nusc_laq_v2_teacher_stage1_e3_ddp4/iter_43900_ema.pth
run e0nuim configs/nuscenes/v2_teacher/stage1/test_e0_ddp4.py      results/hipad_nusc_laq_v2_teacher_stage1_e0_nuim_ddp4/iter_43900_ema.pth
echo "[$(date)] 전체 끝" >> $LOG
