#!/bin/bash
# 수정(2026-12-03): 센서 감독 교사 v4HS — train 센서 정답 생성 실행기(CPU). DA 산출(da_train_f16.npy)이 끝나기를 기다렸다가 합친다. 새 파일.
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
CUDA_VISIBLE_DEVICES="" python tools/teacher_v4hs/sensor_targets_v4hs.py --jobs 64
