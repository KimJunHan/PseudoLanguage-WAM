#!/bin/bash
# 수정(2026-11-25): 사용자 지시 "앙상블 교사 train 부분집합 상한" — 새 파일. 3 모델 train 부분집합 추론이 끝나면
#   (1) ImageNet·공유 FFN 모델 단독 평가, (2) 3 모델 융합(ensemble_fuse.py, val 과 같은 규칙) → 평가. 모두 CPU, 병렬.
set -u
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source /home1/irteam/data-vol1/hipad_env.sh
export CUDA_VISIBLE_DEVICES="" PYTHONPATH=.
O=results/lang_distill_study_20261125
S=/tmp/claude-500/-home1-irteam/9142824c-7fdd-4592-9e1c-5aabf35ddaac/scratchpad/eval_trainsub_copy.sh
until grep -aq "전체 끝" $O/trainsub_infer_s1.log; do sleep 60; done
for m in e3in e0nuim; do setsid nohup bash $S $O/trainsub_s1_$m >/dev/null 2>&1 & done
mkdir -p $O/trainsub_ens3
python tools/lang_distill_study/ensemble_fuse.py --inputs $O/trainsub_s1_e3nuim/results.pkl $O/trainsub_s1_e3in/results.pkl \
  $O/trainsub_s1_e0nuim/results.pkl --out $O/trainsub_ens3/results.pkl >> $O/fuse.log 2>&1
python - <<'PY'
import json
m = json.load(open("results/lang_distill_study_20261125/trainsub_s1_e3nuim/meta.json"))
m["checkpoint"] = "ensemble(e3nuim,e3in,e0nuim) tools/lang_distill_study/ensemble_fuse.py"
m["tool"] = "tools/lang_distill_study/ensemble_fuse.py (기준 모델 meta 복사, 부분집합 정의·config 그대로)"
json.dump(m, open("results/lang_distill_study_20261125/trainsub_ens3/meta.json", "w"), indent=1)
PY
setsid nohup bash $S $O/trainsub_ens3 >/dev/null 2>&1 &
echo "[$(date)] after_infer 완료" >> $O/fuse.log
