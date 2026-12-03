#!/bin/bash
# 수정(2026-12-02): 새 파일 — 군 grpo_prec(사전 등록 docs/teacher_spatial_improve_20261202.md §9, PREREG2.sha256). 사본으로 실행.
# 수정(2026-12-03): 사본 — 04:54 IndexError(4 프레임 행의 표집 묶음 영상 자르기) 수정판 grpo_mfpcg_prec_v2.py 로 재기동.
# 사용: run_tsi_prec.sh <GPU> <NEED_GB>   (GPU1 금지)
set -euo pipefail
GPU=$1; NEED=${2:-40}
[ "$GPU" = "1" ] && { echo "GPU1 금지"; exit 2; }
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
R=results/teacher_spatial_improve_20261202; OUT=$R/arm_grpo_prec; mkdir -p $OUT; LOG=$OUT/run.log
GA=results/teacher_geom_accuracy_20261201
log(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $LOG; }
free_gb(){ nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits -i $GPU | awk -F', ' '{print int(($1-$2)/1024)}'; }
wait_mem(){ while [ "$(free_gb)" -lt "$1" ]; do [ -f $R/STOP ] && { log "STOP"; exit 0; }; sleep 120; done; }
export CUDA_VISIBLE_DEVICES=$GPU HIPAD_ALLOW_GPU0=1 OMP_NUM_THREADS=4
# E1000 행(sha1 순 앞 1,000 표본 × 6 캠)
if [ ! -f $OUT/eval_4F_E1000.jsonl ]; then
  python - <<PY
import json, sys
sys.path.insert(0, "tools/teacher_geom_accuracy")
import tga_common as G
keep = set(sorted(G.load_sets()["E"], key=G.sha1)[:1000])
n = 0
with open("$OUT/eval_4F_E1000.jsonl", "w") as f:
    for l in open("$GA/mf_data/eval_4F.jsonl"):
        if json.loads(l)["token"] in keep:
            f.write(l); n += 1
assert n == 6000, n
print("E1000 행", n)
PY
fi
if [ ! -f $OUT/train/final/done.json ]; then
  wait_mem $NEED; log "grpo_prec 학습 시작 GPU=$GPU 여유 $(free_gb) GB"
  python tools/teacher_spatial_improve/grpo_mfpcg_prec_v2.py --out $OUT/train --sft_run $GA/pilot_4F/train --rows $GA/mf_data/train_4F.jsonl \
     --steps 120 --prompts 8 --group 6 --temperature 1.0 --max_new_tokens 4588 --lr 2e-5 --warmup 10 --beta 0.04 --r 16 --alpha 32 \
     --micro 4 --seed 0 --save_every 10 --resume >> $OUT/train.log 2>&1
  log "학습 끝 $(tail -1 $OUT/train/train_log.jsonl)"
fi
[ -f $R/STOP ] && { log STOP; exit 0; }
wait_mem 30; log "E1000 생성 시작"
python tools/teacher_spatial_improve/gen_grpo_eval.py --grpo_run $OUT/train --rows $OUT/eval_4F_E1000.jsonl --out $OUT/gen_eval_4F_E1000.jsonl --batch 32 >> $OUT/gen.log 2>&1
log "E1000 생성 끝"
