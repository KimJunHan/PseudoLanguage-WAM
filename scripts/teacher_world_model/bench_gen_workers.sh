#!/bin/bash
# 수정(2026-11-26): 사용자 지시 "VRAM 최대 사용" — 생성 작업자 수·배치 처리량 측정(5 분 안팎) + 단일 작업자와 내용 일치 확인. 새 파일. GPU3.
set -u
source /home1/irteam/data-vol1/hipad_env.sh
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
export PYTHONPATH=. TOKENIZERS_PARALLELISM=false CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=3
B=results/teacher_world_model_20261126/wm_full/bench; R=$B/rows288.jsonl; RUN=results/teacher_world_model_20261126/wm_pilot/W
G=tools/teacher_world_model/wm_pilot/gen_wm_fast.py
t() { date +%s; }
run_cfg() {  # $1 이름 $2 작업자 수 $3 배치
  local s=$(t); local pids=()
  for i in $(seq 0 $(( $2 - 1 ))); do
    python $G --run $RUN --rows $R --out $B/$1_w$i.jsonl --shard $i/$2 --batch $3 --max_new_tokens 3793 > $B/$1_w$i.log 2>&1 & pids+=($!)
  done
  local peak=0
  while :; do alive=0; for p in "${pids[@]}"; do kill -0 $p 2>/dev/null && alive=1; done; [ $alive = 0 ] && break
    m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 3); [ $m -gt $peak ] && peak=$m; sleep 5; done
  for p in "${pids[@]}"; do wait $p || echo "$1 작업자 실패"; done
  echo "$1 workers=$2 batch=$3 rows=288 sec=$(( $(t) - s )) gpu3_peak_MiB=$peak" | tee -a $B/bench.txt
}
run_cfg w1b48 1 48
run_cfg w1b96 1 96
run_cfg w2b48 2 48
run_cfg w4b48 4 48
python - <<'PY' | tee -a $B/bench.txt
import json, glob
B = "results/teacher_world_model_20261126/wm_full/bench"
def load(name):
    d = {}
    for f in glob.glob(f"{B}/{name}_w*.jsonl"):
        for l in open(f):
            r = json.loads(l); d[(r["token"], r["cam"])] = r["gen_text"]
    return d
ref = load("w1b48")
for n in ("w1b96", "w2b48", "w4b48"):
    o = load(n); same = sum(o.get(k) == v for k, v in ref.items())
    print(f"{n}: 행 {len(o)}/{len(ref)}, 단일 b48 과 gen_text 같은 행 {same}/{len(ref)}")
PY
