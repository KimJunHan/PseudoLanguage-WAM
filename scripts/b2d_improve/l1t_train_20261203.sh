#!/bin/bash
# 수정(2026-12-03): 새 파일 — L1-T 머리 G/S/O × 시드 0/1/2 학습(GPU3, ≤ 3 GPU-h). 판정(judge)은 사전 등록 해시 확인 뒤 따로.
source /home1/irteam/data-vol1/hipad_env.sh || exit 1
cd /home1/irteam/data-vol1/src/HiP-AD_refactor || exit 1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=3 OPENBLAS_CORETYPE=SkylakeX PYTHONPATH=$PWD
python tools/b2d_improve/l1t_head_20261203.py train --seeds 0,1,2 --arms G,S,O && touch results/b2d_improve_20261203/l1t/TRAIN_DONE
