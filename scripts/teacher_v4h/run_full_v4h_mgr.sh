#!/bin/bash
# 수정(2026-12-03): 교사 v4H 본 학습 관리기 — 새 파일(사본으로 실행). 사용자 "v4에 붙여서 같이진행하자".
#  fold A(GPU GA, 기본 3)·fold B(GPU GB, 기본 2) v4H SFT → 병합(bf16 텍스트용·fp32 머리용, CPU) → hold-out 머리 → τ(train 쪽)
#  → [A 가 먼저 끝나면] E1000 중간 판독(보고) → val 텍스트 생성 + 머리 → G1(score_v4) · G2(score_v4h) 1 회.
#  GPU0·GPU1 은 쓰지 않는다. 중지 = results/teacher_v4h_20261203/STOP
set -uo pipefail
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
R=results/teacher_v4h_20261203; F=$R/full; mkdir -p $F
V4=results/teacher_v4_20261203
GA=${GA:-3}; GB=${GB:-2}
STU=results/eval_prevfinal_m0_ema_det_sel_scenereset/results_nusc.json
log(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $F/run.log; }
pick(){ local need=$1 g free; while true; do
  [ -f $R/STOP ] && { log STOP; exit 0; }
  for g in $2; do
    [ "$g" = 0 ] || [ "$g" = 1 ] && continue
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $g)
    [ "$free" -ge $((need*1024)) ] && { echo $g; return; }
  done; sleep 120; done; }
sft(){ local f=$1 g=$2
  CUDA_VISIBLE_DEVICES=$g python tools/teacher_v4h/run_sft_v4h.py --fold $f --data_dir data/vla_teacher/v4 \
    --base results/vla_teacher/merged_fold${f}_qa --max_answer_tokens 1400 --batch 1 --accum 16 --epochs 1 \
    --system data --prev on --max_vram_gb 38 --holdout_every 100000 --save_every 50 --workers 6 --seed 0 \
    --out $F/sft_$f $([ -f $F/sft_$f/latest/trainer_state.pt ] && echo --resume) >> $F/sft_$f.log 2>&1
}
post(){ local f=$1 g
  [ -f $F/merged_$f/config.json ] || { log "병합 $f bf16"; CUDA_VISIBLE_DEVICES="" python tools/vla_teacher_v3/merge_v3.py --adapter $F/sft_$f/final --out $F/merged_$f >> $F/merge_$f.log 2>&1 || return 1; }
  [ -f $F/merged_${f}_fp32/config.json ] || { log "병합 $f fp32"; CUDA_VISIBLE_DEVICES="" python tools/vla_teacher_v3/merge_v3.py --adapter $F/sft_$f/final --out $F/merged_${f}_fp32 --dtype fp32 >> $F/merge_$f.log 2>&1 || return 1; }
  python - "$F/sft_$f/holdout_scenes.json" "$F/holdout_$f.json" <<'EOF' || return 1
import json, sys
sc = set(json.load(open(sys.argv[1]))["scenes"])
tk = []
for line in open("data/vla_teacher/v4/teacher_gt_train.jsonl"):
    e = json.loads(line)
    if e["scene_token"] in sc:
        tk.append(e["token"])
json.dump({"tokens": tk, "rule": "holdout scenes of this fold (train side)"}, open(sys.argv[2], "w"))
print(len(tk))
EOF
  if [ ! -f $R/tau_v4H_$f.json ]; then
    g=$(pick 22 "$3"); log "hold-out $f 머리 추론 GPU$g"
    CUDA_VISIBLE_DEVICES=$g python tools/teacher_v4h/infer_head_v4h.py --model $F/merged_${f}_fp32 --head $F/sft_$f/final/reghead.pt \
      --tokens $F/holdout_$f.json --split train --out $F/head_holdout_$f.pkl --batch 2 >> $F/infer_$f.log 2>&1 || return 1
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 python tools/teacher_v4h/score_v4h.py --mode tau --head $F/head_holdout_$f.pkl --split train --tag v4H_$f >> $F/tau_$f.log 2>&1 || return 1
    log "τ_$f $(tail -1 $F/tau_$f.log)"
  fi
}
e1000(){ local g   # 보고 전용(사전 등록 §5)
  grep -q "생성 끝" $F/gen_E1000_A.log 2>/dev/null || { g=$(pick 32 "$GA $GB"); log "E1000 텍스트 생성(A) GPU$g"
    CUDA_VISIBLE_DEVICES=$g python tools/teacher_v4/gen_v4.py --model $F/merged_A --tokens $V4/E1000_tokens.json --split train \
      --out $F/gen_E1000_A.jsonl --batch 8 --max_vram_gb 30 >> $F/gen_E1000_A.log 2>&1 || return 1; }
  [ -f $F/head_E1000_A.pkl.done ] || { g=$(pick 22 "$GA $GB"); log "E1000 머리(A) GPU$g"
    CUDA_VISIBLE_DEVICES=$g python tools/teacher_v4h/infer_head_v4h.py --model $F/merged_A_fp32 --head $F/sft_A/final/reghead.pt \
      --tokens $V4/E1000_tokens.json --split train --out $F/head_E1000_A.pkl --batch 2 >> $F/infer_A.log 2>&1 && touch $F/head_E1000_A.pkl.done || return 1; }
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 python tools/teacher_v4/score_v4.py --gen $F/gen_E1000_A.jsonl --split train --tag v4H_A_E1000 >> $F/judge_E1000.log 2>&1
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 python tools/teacher_v4h/score_v4h.py --mode judge --head $F/head_E1000_A.pkl --split train --tag v4H_A_E1000 --tau_json $R/tau_v4H_A.json >> $F/judge_E1000.log 2>&1
  log "E1000 중간 판독(보고) 끝: $(tail -1 $F/judge_E1000.log | cut -c1-300)"
}
valrun(){ local f=$1 vf g
  vf=$([ $f = A ] && echo B || echo A)
  grep -q "생성 끝" $F/gen_val$vf.log 2>/dev/null || { g=$(pick 32 "$2"); log "val.$vf 텍스트 생성(교사 $f) GPU$g"
    CUDA_VISIBLE_DEVICES=$g python tools/teacher_v4/gen_v4.py --model $F/merged_$f --tokens $V4/val${vf}_tokens.json --split val \
      --out $F/gen_val$vf.jsonl --batch 8 --max_vram_gb 30 >> $F/gen_val$vf.log 2>&1 || return 1; }
  [ -f $F/head_val$vf.pkl.done ] || { g=$(pick 22 "$2"); log "val.$vf 머리(교사 $f) GPU$g"
    CUDA_VISIBLE_DEVICES=$g python tools/teacher_v4h/infer_head_v4h.py --model $F/merged_${f}_fp32 --head $F/sft_$f/final/reghead.pt \
      --tokens $V4/val${vf}_tokens.json --split val --out $F/head_val$vf.pkl --batch 2 >> $F/infer_$f.log 2>&1 && touch $F/head_val$vf.pkl.done || return 1; }
}

log "관리기 시작 pid $$ (fold A GPU$GA, fold B GPU$GB)"
PA=""; PB=""
[ -f $F/sft_A/final/adapter_config.json ] || { sft A $GA & PA=$!; echo $PA > $F/sft_A.pid; log "SFT A 시작 GPU$GA pid $PA"; }
[ -f $F/sft_B/final/adapter_config.json ] || { sft B $GB & PB=$!; echo $PB > $F/sft_B.pid; log "SFT B 시작 GPU$GB pid $PB"; }
doneA=0; e1k=0
while true; do
  [ -f $R/STOP ] && { log STOP; exit 0; }
  a=0; b=0
  [ -f $F/sft_A/final/adapter_config.json ] && a=1
  [ -f $F/sft_B/final/adapter_config.json ] && b=1
  if [ -n "$PA" ] && [ $a = 0 ] && ! kill -0 $PA 2>/dev/null; then log "SFT A 비정상 종료(final 없음) — 원인 확인 필요(자동 재시작 안 함)"; exit 1; fi
  if [ -n "$PB" ] && [ $b = 0 ] && ! kill -0 $PB 2>/dev/null; then log "SFT B 비정상 종료(final 없음) — 원인 확인 필요(자동 재시작 안 함)"; exit 1; fi
  if [ $a = 1 ] && [ $doneA = 0 ]; then log "SFT A 끝"; post A x "$GA $GB" || { log "A 후처리 실패"; exit 1; }; doneA=1; fi
  if [ $doneA = 1 ] && [ $b = 0 ] && [ $e1k = 0 ]; then e1000 || log "E1000 판독 실패(보고 전용 — 본 판정 계속)"; e1k=1; fi
  [ $a = 1 ] && [ $b = 1 ] && break
  sleep 120
done
log "SFT B 끝"; post B x "$GB $GA" || { log "B 후처리 실패"; exit 1; }
[ $doneA = 1 ] || { post A x "$GA $GB" || { log "A 후처리 실패"; exit 1; }; }
valrun A "$GA $GB" & ja=$!; valrun B "$GB $GA" & jb=$!
wait $ja; ra=$?; wait $jb; rb=$?
[ $ra = 0 ] && [ $rb = 0 ] || { log "val 추론 실패 A=$ra B=$rb"; exit 1; }
cat $F/gen_valA.jsonl $F/gen_valB.jsonl > $F/gen_val_all.jsonl
python - <<EOF
import json, pickle
a = pickle.load(open("$F/head_valA.pkl", "rb")); b = pickle.load(open("$F/head_valB.pkl", "rb"))
a.update(b); pickle.dump(a, open("$F/head_val_all.pkl", "wb"))
tof = {t: "B" for t in json.load(open("$V4/valA_tokens.json"))["tokens"]}
tof.update({t: "A" for t in json.load(open("$V4/valB_tokens.json"))["tokens"]})
json.dump(tof, open("$F/val_teacher_of.json", "w"))
EOF
log "val 판정(1 회, CPU) G1 텍스트"
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 python tools/teacher_v4/score_v4.py --gen $F/gen_val_all.jsonl --split val --tag v4H_full_val >> $F/judge_val.log 2>&1
log "G1 $(tail -1 $F/judge_val.log | cut -c1-300)"
log "val 판정 G2 머리 + 학생 비교"
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 python tools/teacher_v4h/score_v4h.py --mode judge --head $F/head_val_all.pkl --split val --tag v4H_full_val \
  --tau_json $R/tau_v4H_A.json $R/tau_v4H_B.json --teacher_of $F/val_teacher_of.json --student_res $STU >> $F/judge_val.log 2>&1
log "G2 $(tail -1 $F/judge_val.log | cut -c1-300)"
echo "- $(date '+%Y-%m-%d %H:%M') 교사 v4H val 판정 끝: G1 results/teacher_v4_20261203/judge_v4H_full_val.json, G2·학생 비교 results/teacher_v4h_20261203/judge_v4H_full_val.json" >> TODO.md
