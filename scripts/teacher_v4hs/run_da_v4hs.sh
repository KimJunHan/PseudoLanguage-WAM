#!/bin/bash
# 수정(2026-12-03): 센서 감독 교사 v4HS — DA V2 조밀 깊이(train, 현재 프레임 6 캠) 실행기. 새 파일.
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
CUDA_VISIBLE_DEVICES=${G:-3} python tools/teacher_v4hs/da_depth_v4hs.py --batch 64
