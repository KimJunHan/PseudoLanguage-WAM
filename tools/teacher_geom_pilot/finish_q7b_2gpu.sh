#!/bin/bash
# 수정(2026-11-25 16:10): 사용자 결정 "GPU1 이 비었으니 7B 갈래에 붙여 빨리 끝내라" — 새 파일.
#   학습(GPU3, 진행 중 python)은 그대로 둔다(DDP 전환 = 데이터 순서·레시피 변경이라 하지 않음).
#   run_arm.sh q7b 의 학습 뒤 단계(생성·채점)를 이 스크립트가 맡는다: 학습 완료(final/done.json) 를 기다려
#   평가 행을 (token, cam) 순서 2 등분해 GPU3(0/2)·GPU1(1/2) 에서 동시에 생성 → 합쳐 채점. 같은 탐욕 복호라 결과는 한 GPU 와 같은 정의.
set -u
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source /home1/irteam/data-vol1/hipad_env.sh
export PYTHONPATH=. TOKENIZERS_PARALLELISM=false
O=results/teacher_geom_pilot_20261125/q7b
TRAIN_PID=$1
while [ ! -f $O/final/done.json ]; do
  if ! kill -0 $TRAIN_PID 2>/dev/null && [ ! -f $O/final/done.json ]; then echo "[$(date)] 학습 프로세스 종료됐는데 done.json 없음 — 중단"; exit 1; fi
  sleep 60
done
echo "[$(date)] 7B 학습 완료 → 생성 2 분할(GPU3 0/2, GPU1 1/2)"
for g in 3 1; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $g)
  [ $(( used / 1024 + 60 )) -gt 140 ] && { echo "[$(date)] GPU$g 메모리 부족(${used} MiB) — 중단"; exit 1; }
done
CUDA_VISIBLE_DEVICES=3 python tools/teacher_geom_pilot/gen_pcg.py --run $O --out $O/gen_eval_s0.jsonl --shard 0/2 --batch 24 > $O/gen_s0.log 2>&1 &
P0=$!
CUDA_VISIBLE_DEVICES=1 python tools/teacher_geom_pilot/gen_pcg.py --run $O --out $O/gen_eval_s1.jsonl --shard 1/2 --batch 24 > $O/gen_s1.log 2>&1 &
P1=$!
wait $P0; r0=$?; wait $P1; r1=$?
[ $r0 -eq 0 ] && [ $r1 -eq 0 ] || { echo "[$(date)] 생성 실패 rc=$r0/$r1"; exit 1; }
cat $O/gen_eval_s0.jsonl $O/gen_eval_s1.jsonl > $O/gen_eval.jsonl
echo "[$(date)] 7B 채점"
CUDA_VISIBLE_DEVICES="" python tools/teacher_geom_pilot/eval_pcg.py --pcg $O/gen_eval.jsonl --out $O/eval.json > $O/eval.log 2>&1 \
  || { echo "[$(date)] 채점 실패"; exit 1; }
echo "[$(date)] 7B 완료"
