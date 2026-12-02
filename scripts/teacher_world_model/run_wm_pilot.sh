#!/bin/bash
# 수정(2026-11-26): 사용자 지시 "2B 세계 모델 SFT 사전 시험(GPU3 만, ≤ 하루)" — 새 파일. 학습 → 생성 → 채점 순서 실행.
#   사용: setsid nohup bash scripts/teacher_world_model/run_wm_pilot.sh > results/teacher_world_model_20261126/wm_pilot/run.log 2>&1 &
#   GPU3 고정(GPU1·2 = B2D 폐쇄루프, GPU0 = 다른 에이전트). 단계마다 끝난 산출물이 있으면 건너뛰지 않고 '이어서' 한다(학습 --resume, 생성 jsonl 이어쓰기).
set -u
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source /home1/irteam/data-vol1/hipad_env.sh
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
export PYTHONPATH=. TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=3
O=results/teacher_world_model_20261126/wm_pilot; D=$O/data; T=tools/teacher_world_model/wm_pilot
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 3)
if [ "$used" -gt 20000 ]; then echo "[$(date)] GPU3 사용 중 ${used} MiB — 시작 안 함"; exit 1; fi
train() {  # $1 arm $2 data
  if [ -f $O/$1/final/done.json ]; then echo "[$(date)] $1 학습 완료돼 있음"; return 0; fi
  echo "[$(date)] $1 학습 시작"
  python $T/train_wm_sft.py --data $2 --out $O/$1 --workers 8 --save_every 100 $( [ -f $O/$1/latest/state.pt ] && echo --resume ) \
    || { echo "[$(date)] $1 학습 실패"; exit 1; }
}
gen() {  # $1 arm $2 rows $3 out
  echo "[$(date)] $1 생성 $2"
  python $T/gen_wm_fast.py --run $O/$1 --rows $2 --out $3 --batch 48 || { echo "[$(date)] 생성 실패 $2"; exit 1; }
}
train W $D/train_W.jsonl
gen W $D/eval_W.jsonl $O/W/gen_eval_W.jsonl
gen W $D/eval_W1F.jsonl $O/W/gen_eval_W1F.jsonl      # 검토 B: 한 프레임 대조(V1)
CUDA_VISIBLE_DEVICES="" python $T/eval_wm.py --only_W --out $O/eval_W_only.json > $O/eval_W_only.log 2>&1 \
  || { echo "[$(date)] W 채점 실패 — 멈춤(판정 지점 보존)"; exit 1; }
# 검토 B: 사전 등록 조기 중단 — W 의 형식 보호 조건(상한 도달·형식 오류)이 깨지면 같은 형식의 WA 도 같은 이유로 깨지므로 WA 를 돌리지 않는다
python - <<'PY' || { echo "[$(date)] W 형식 보호 조건 실패 — WA 기동 안 함(§5.4 조기 중단)"; exit 0; }
import json, sys
g = json.load(open("results/teacher_world_model_20261126/wm_pilot/eval_W_only.json"))["verdict_W"]["guards"]
print("W 보호 조건", g); sys.exit(0 if g["hit_max"] and g["bad_lines"] else 1)
PY
train WA $D/train_WA.jsonl
gen WA $D/eval_WA_gt.jsonl $O/WA/gen_eval_WA_gt.jsonl
gen WA $D/eval_WA_drop.jsonl $O/WA/gen_eval_WA_drop.jsonl
gen WA $D/eval_WA_probe.jsonl $O/WA/gen_eval_WA_probe.jsonl
CUDA_VISIBLE_DEVICES="" python $T/eval_wm.py --out $O/eval.json > $O/eval.log 2>&1 || { echo "[$(date)] 채점 실패"; exit 1; }
echo "[$(date)] 완료"
