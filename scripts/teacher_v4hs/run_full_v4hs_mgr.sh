#!/bin/bash
# 수정(2026-12-03): 센서 감독 교사 v4HS 본 학습 관리기 — scripts/teacher_v4h/run_full_v4h_mgr.sh 사본(사본으로 실행). 사전 등록 docs/teacher_v4hs_prereg_20261203.md.
#  v4H 관리기와 같은 단계: fold A(GPU GA, 기본 3)·fold B(GPU GB, 기본 2) SFT → 병합(bf16 텍스트용·fp32 머리용, CPU) → hold-out 머리 → τ(train 쪽)
#  → val 텍스트 생성(G1) + 머리(G2) → 판정 1 회. 바뀐 점: (1) 진입 run_sft_v4hs.py·채점 score_v4hs.py·출력 results/teacher_v4hs_20261203,
#  (2) 사용자 12-04 ③ 투기적 겹치기: 각 fold 는 끝나는 즉시 후처리(병합·τ)한다(v4H 는 B 를 두 fold 끝난 뒤 병합) → 층 훑기·캐시 실행기가 바로 쓸 수 있게,
#  (3) E1000 중간 판독(보고 전용)은 생략(GPU 를 층 훑기·캐시에 쓴다), (4) 후처리·판정 GPU 후보에 GPU0(비었을 때, HIPAD_ALLOW_GPU0=1) 추가. GPU1 금지.
#  판정 경로가 GPU 메모리 우선: 층 훑기·캐시 실행기는 여유 ≥ 필요 + 예약 34 GB 일 때만 시작한다.
#  중지 = results/teacher_v4hs_20261203/STOP
set -uo pipefail
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
R=results/teacher_v4hs_20261203; F=$R/full; mkdir -p $F
V4=results/teacher_v4_20261203
GA=${GA:-3}; GB=${GB:-2}
STU=results/eval_prevfinal_m0_ema_det_sel_scenereset/results_nusc.json
log(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $F/run.log; }
pick(){ local need=$1 g free; while true; do
  [ -f $R/STOP ] && { log STOP; exit 0; }
  for g in $2 0; do
    [ "$g" = 1 ] && continue
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $g)
    [ "$free" -ge $((need*1024)) ] && { echo $g; return; }
  done; sleep 120; done; }
g0(){ [ "$1" = 0 ] && echo 1 || echo 0; }
sft(){ local f=$1 g=$2
  CUDA_VISIBLE_DEVICES=$g python tools/teacher_v4hs/run_sft_v4hs.py --fold $f --data_dir data/vla_teacher/v4 \
    --base results/vla_teacher/merged_fold${f}_qa --max_answer_tokens 1400 --batch 1 --accum 16 --epochs 1 \
    --system data --prev on --max_vram_gb 38 --holdout_every 100000 --save_every 50 --workers 6 --seed 0 \
    --out $F/sft_$f $([ -f $F/sft_$f/latest/trainer_state.pt ] && echo --resume) >> $F/sft_$f.log 2>&1
}
post(){ local f=$1 g
  [ -f $F/merged_${f}_fp32/config.json ] || { log "병합 $f fp32"; CUDA_VISIBLE_DEVICES="" python tools/vla_teacher_v3/merge_v3.py --adapter $F/sft_$f/final --out $F/.merged_${f}_fp32.tmp --dtype fp32 >> $F/merge_$f.log 2>&1 || return 1; mv $F/.merged_${f}_fp32.tmp $F/merged_${f}_fp32; touch $F/merged_${f}_fp32.ready; }
  [ -f $F/merged_$f/config.json ] || { log "병합 $f bf16"; CUDA_VISIBLE_DEVICES="" python tools/vla_teacher_v3/merge_v3.py --adapter $F/sft_$f/final --out $F/.merged_$f.tmp >> $F/merge_$f.log 2>&1 || return 1; mv $F/.merged_$f.tmp $F/merged_$f; }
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
  if [ ! -f $R/tau_v4HS_$f.json ]; then
    g=$(pick 22 "$3"); log "hold-out $f 머리 추론 GPU$g"
    CUDA_VISIBLE_DEVICES=$g HIPAD_ALLOW_GPU0=$(g0 $g) python tools/teacher_v4h/infer_head_v4h.py --model $F/merged_${f}_fp32 --head $F/sft_$f/final/reghead.pt \
      --tokens $F/holdout_$f.json --split train --out $F/head_holdout_$f.pkl --batch 2 >> $F/infer_$f.log 2>&1 || return 1
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 python tools/teacher_v4hs/score_v4hs.py --mode tau --head $F/head_holdout_$f.pkl --split train --tag v4HS_$f >> $F/tau_$f.log 2>&1 || return 1
    log "τ_$f $(tail -1 $F/tau_$f.log)"
  fi
  touch $F/post_$f.done
}
valrun(){ local f=$1 vf g
  vf=$([ $f = A ] && echo B || echo A)
  grep -q "생성 끝" $F/gen_val$vf.log 2>/dev/null || { g=$(pick 32 "$2"); log "val.$vf 텍스트 생성(교사 $f) GPU$g"
    CUDA_VISIBLE_DEVICES=$g HIPAD_ALLOW_GPU0=$(g0 $g) python tools/teacher_v4/gen_v4.py --model $F/merged_$f --tokens $V4/val${vf}_tokens.json --split val \
      --out $F/gen_val$vf.jsonl --batch 8 --max_vram_gb 30 >> $F/gen_val$vf.log 2>&1 || return 1; }
  [ -f $F/head_val$vf.pkl.done ] || { g=$(pick 22 "$2"); log "val.$vf 머리(교사 $f) GPU$g"
    CUDA_VISIBLE_DEVICES=$g HIPAD_ALLOW_GPU0=$(g0 $g) python tools/teacher_v4h/infer_head_v4h.py --model $F/merged_${f}_fp32 --head $F/sft_$f/final/reghead.pt \
      --tokens $V4/val${vf}_tokens.json --split val --out $F/head_val$vf.pkl --batch 2 >> $F/infer_$f.log 2>&1 && touch $F/head_val$vf.pkl.done || return 1; }
}

log "관리기 시작 pid $$ (fold A GPU$GA, fold B GPU$GB)"
PA=""; PB=""
[ -f $F/sft_A/final/adapter_config.json ] || { sft A $GA & PA=$!; echo $PA > $F/sft_A.pid; log "SFT A 시작 GPU$GA pid $PA"; }
[ -f $F/sft_B/final/adapter_config.json ] || { sft B $GB & PB=$!; echo $PB > $F/sft_B.pid; log "SFT B 시작 GPU$GB pid $PB"; }
doneA=0; doneB=0
while true; do
  [ -f $R/STOP ] && { log STOP; exit 0; }
  a=0; b=0
  [ -f $F/sft_A/final/adapter_config.json ] && a=1
  [ -f $F/sft_B/final/adapter_config.json ] && b=1
  if [ -n "$PA" ] && [ $a = 0 ] && ! kill -0 $PA 2>/dev/null; then log "SFT A 비정상 종료(final 없음) — 원인 확인 필요(자동 재시작 안 함)"; exit 1; fi
  if [ -n "$PB" ] && [ $b = 0 ] && ! kill -0 $PB 2>/dev/null; then log "SFT B 비정상 종료(final 없음) — 원인 확인 필요(자동 재시작 안 함)"; exit 1; fi
  if [ $a = 1 ] && [ $doneA = 0 ]; then log "SFT A 끝"; post A x "$GA $GB" || { log "A 후처리 실패"; exit 1; }; doneA=1; fi
  if [ $b = 1 ] && [ $doneB = 0 ]; then log "SFT B 끝"; post B x "$GB $GA" || { log "B 후처리 실패"; exit 1; }; doneB=1; fi
  [ $doneA = 1 ] && [ $doneB = 1 ] && break
  sleep 120
done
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
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 python tools/teacher_v4/score_v4.py --gen $F/gen_val_all.jsonl --split val --tag v4HS_full_val >> $F/judge_val.log 2>&1
log "G1 $(tail -1 $F/judge_val.log | cut -c1-300)"
log "val 판정 G2 머리 + 학생 비교"
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 python tools/teacher_v4hs/score_v4hs.py --mode judge --head $F/head_val_all.pkl --split val --tag v4HS_full_val \
  --tau_json $R/tau_v4HS_A.json $R/tau_v4HS_B.json --teacher_of $F/val_teacher_of.json --student_res $STU >> $F/judge_val.log 2>&1
log "G2 $(tail -1 $F/judge_val.log | cut -c1-300)"
python - <<EOF >> $F/run.log
import json
g1 = json.load(open("results/teacher_v4_20261203/judge_v4HS_full_val.json"))["verdict"]
g2 = json.load(open("$R/judge_v4HS_full_val.json"))["verdict_head"]
p1 = bool(g1.get("TEACHER_PASS", g1.get("PASS"))); p2 = bool(g2["PASS"])
json.dump(dict(G1=g1, G2=g2, G1_pass=p1, G2_pass=p2, V4HS_PASS=p1 and p2), open("$R/V4HS_VERDICT.json", "w"), indent=1, default=str)
print("V4HS_PASS", p1 and p2)
EOF
[ -f $R/V4HS_VERDICT.json ] && python -c "import json,sys;sys.exit(0 if json.load(open('$R/V4HS_VERDICT.json'))['V4HS_PASS'] else 1)" && touch $R/V4HS_PASS || touch $R/V4HS_FAIL
echo "- $(date '+%Y-%m-%d %H:%M') 교사 v4HS val 판정 끝: G1 results/teacher_v4_20261203/judge_v4HS_full_val.json, G2·학생 비교 $R/judge_v4HS_full_val.json, 종합 $R/V4HS_VERDICT.json" >> TODO.md
