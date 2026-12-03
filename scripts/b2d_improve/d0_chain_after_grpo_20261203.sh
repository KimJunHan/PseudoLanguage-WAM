#!/bin/bash
# 수정(2026-12-03): 새 파일 — D0 이어 돌리기: 이미 도는 grpo 추론(pid 인자)이 끝나면 결과를 확인해 .infer_done 을 남기고,
#   d0_openloop_reset_20261203.sh 를 ORDER="stage2" 로 부른다(SFT·횡 항 v2 는 GPU 시간 때문에 뒤로 미룸, 필요 시 ORDER 로 따로).
R=/home1/irteam/data-vol1/src/HiP-AD_refactor; cd $R
P=$1; O=evaluation/b2d_d0_grpo_reset_20261203
while kill -0 $P 2>/dev/null; do sleep 60; done
if [ -f $O/results.pkl ] && grep -q "plan_L2_3s" $O/eval_*.log; then touch $O/.infer_done; echo "[$(date '+%F %T')] grpo 완료 확인"; else echo "[중단] grpo 결과 없음"; exit 1; fi
ORDER="${ORDER2:-stage2}" bash scripts/b2d_improve/d0_openloop_reset_20261203.sh
