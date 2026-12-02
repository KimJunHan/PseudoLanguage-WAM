#!/bin/bash
# 수정(2026-11-25 18:35): finish_gen.sh 의 사본 — 생성기를 gen_pcg_fast.py(끝난 행을 배치에서 빼는 같은 탐욕 복호, HF generate 와 48/48 동일)로 바꿈. 실행 중 원본은 편집하지 않음.
#   생성 속도 근본 수정: 학습된 2B 생성 실측 2.6 s/캠 영상(배치 24) — 원인 = 탐욕 복호가 배치 안에서 가장 긴 행(생성 상한 2,600 토큰까지 반복하는
#   약 6 % 행)이 끝날 때까지 배치 전체가 돌고, 한 step 비용(≈28 ms)이 가중치 대역폭(≈2 ms)이 아니라 고정 비용에 묶여 있다.
#   → 배치를 키워 step 고정 비용을 더 많은 영상에 나눈다(상한·복호 규칙 불변, 반복 행은 그대로 남아 보호 조건 hit_max 로 채점된다).
#   사용: setsid nohup bash finish_gen.sh <arm> <batch> <학습 PID|none> <gpu,gpu,...> > log 2>&1 &
#   GPU 가 여럿이면 평가 행을 (token, cam) 순서로 n 등분해 동시에 생성(gen_eval_s<i>.jsonl) → 합쳐 채점.
set -u
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source /home1/irteam/data-vol1/hipad_env.sh
export PYTHONPATH=. TOKENIZERS_PARALLELISM=false
ARM=$1; BATCH=$2; TRAIN_PID=$3; IFS=, read -ra GPUS <<< "$4"
O=results/teacher_geom_pilot_20261125/$ARM
for g in "${GPUS[@]}"; do case "$g" in 2) echo "GPU2 금지"; exit 1;; esac; done
while [ ! -f $O/final/done.json ]; do
  if [ "$TRAIN_PID" = "none" ] || ! kill -0 $TRAIN_PID 2>/dev/null; then
    [ -f $O/final/done.json ] || { echo "[$(date)] 학습 완료 표시 없음 — 중단"; exit 1; }
  fi
  sleep 60
done
N=${#GPUS[@]}
echo "[$(date)] $ARM 생성 시작 배치 $BATCH, GPU ${GPUS[*]} ($N 분할)"
PIDS=()
for i in "${!GPUS[@]}"; do
  g=${GPUS[$i]}
  if [ $N -eq 1 ]; then OUT=$O/gen_eval.jsonl; else OUT=$O/gen_eval_s$i.jsonl; fi
  CUDA_VISIBLE_DEVICES=$g python tools/teacher_geom_pilot/gen_pcg_fast.py --run $O --out $OUT --shard $i/$N --batch $BATCH \
      > $O/gen_s${i}_b${BATCH}.log 2>&1 &
  PIDS+=($!)
done
rc=0; for p in "${PIDS[@]}"; do wait $p || rc=1; done
[ $rc -eq 0 ] || { echo "[$(date)] 생성 실패"; exit 1; }
if [ $N -gt 1 ]; then cat $(for i in "${!GPUS[@]}"; do echo $O/gen_eval_s$i.jsonl; done) > $O/gen_eval.jsonl; fi
echo "[$(date)] $ARM 채점"
CUDA_VISIBLE_DEVICES="" python tools/teacher_geom_pilot/eval_pcg.py --pcg $O/gen_eval.jsonl --out $O/eval.json > $O/eval.log 2>&1 \
  || { echo "[$(date)] 채점 실패"; exit 1; }
echo "[$(date)] $ARM 완료"
