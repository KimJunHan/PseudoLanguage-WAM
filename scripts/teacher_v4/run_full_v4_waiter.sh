#!/bin/bash
# 수정(2026-12-03): 교사 v4 본 학습 대기 실행기(사용자 12-03 18:4x "일단 지금 진행중인 내용은 끝내자" + 안 (a)). 사본으로 실행.
#  - fold B 본 SFT: GPU 0/2/3 중 여유 ≥ 42 GB 가 연속 3 회(60 s 간격) 확인되면 즉시 시작(파일럿 판정 전 선행). GPU1 금지, GPU0 은 HIPAD_ALLOW_GPU0=1 로 허용.
#  - fold A 본 SFT: 파일럿 판정(judge_pilotA_E1000.json) PASS 뒤에만, 같은 GPU 조건으로 시작(사전 등록 §3.1).
#  - 파일럿 판정 FAIL → fold B 중지·결과 폐기(디렉터리 이름 _discarded), 본 학습 없음.
#  - A·B SFT 끝 → 병합 → val 생성(A→val.B, B→val.A) → val 1 회 판정(§3.2). 실행 중인 작업은 건드리지 않는다.
set -uo pipefail
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
export HIPAD_ALLOW_GPU0=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
R=results/teacher_v4_20261203; F=$R/full; mkdir -p $F
J=$R/judge_pilotA_E1000.json
GPUS="0 2 3"
log(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $F/run.log; }
verdict(){ [ -f $J ] || { echo NONE; return; }; python -c "import json;print('PASS' if json.load(open('$J'))['verdict']['PASS'] else 'FAIL')"; }
pick(){ local need=$1 g free; declare -A ok=()
  while true; do
    [ -f $R/STOP ] && { log STOP; return 1; }
    [ "$(verdict)" = FAIL ] && return 1
    for g in $GPUS; do
      [ "$g" = 1 ] && continue
      [ -f $F/claimed_gpu$g ] && { ok[$g]=0; continue; }
      free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $g)
      if [ "$free" -ge $((need*1024)) ]; then ok[$g]=$(( ${ok[$g]:-0} + 1 )); else ok[$g]=0; fi
      if [ "${ok[$g]}" -ge 3 ]; then touch $F/claimed_gpu$g; echo $g; return 0; fi
    done; sleep 60; done; }
sft(){ local f=$1 g
  [ -f $F/sft_$f/DONE ] && return 0
  g=$(pick 42) || return 1
  log "SFT $f 시작 GPU$g (여유 ≥ 42 GB 연속 3 회)"; echo "$g" > $F/sft_$f.gpu
  CUDA_VISIBLE_DEVICES=$g python tools/teacher_v4/sft_v4.py --fold $f --data_dir data/vla_teacher/v4 \
    --base results/vla_teacher/merged_fold${f}_qa --max_answer_tokens 1400 --batch 1 --accum 16 --epochs 1 \
    --system data --prev on --max_vram_gb 38 --holdout_every 100000 --save_every 50 --workers 6 --seed 0 \
    --out $F/sft_$f $([ -f $F/sft_$f/latest/trainer_state.pt ] && echo --resume) >> $F/sft_$f.log 2>&1 &
  local p=$!; echo $p > $F/sft_$f.pid
  while kill -0 $p 2>/dev/null; do
    if [ "$(verdict)" = FAIL ]; then log "파일럿 FAIL → SFT $f 중지·폐기"; kill $p; wait $p; rm -f $F/claimed_gpu$g
      mv $F/sft_$f $F/sft_${f}_discarded_$(date +%m%d%H%M); return 1; fi
    sleep 60; done
  wait $p; local rc=$?; rm -f $F/claimed_gpu$g
  [ $rc = 0 ] || { log "SFT $f 실패 rc=$rc"; return 1; }
  touch $F/sft_$f/DONE; log "SFT $f 끝"
}
post(){ local f=$1 vf g
  vf=$([ $f = A ] && echo B || echo A)
  [ -f $F/merged_$f/config.json ] || { log "병합 $f(CPU)"; CUDA_VISIBLE_DEVICES="" python tools/vla_teacher_v3/merge_v3.py --adapter $F/sft_$f/final --out $F/merged_$f >> $F/merge_$f.log 2>&1 || return 1; }
  # val 생성은 파일럿 PASS 뒤에만(사전 등록: val 은 본 판정 1 회)
  while [ "$(verdict)" != PASS ]; do [ "$(verdict)" = FAIL ] && return 1; sleep 300; done
  if ! grep -q "생성 끝" $F/gen_val$vf.log 2>/dev/null; then
    g=$(pick 32) || return 1; log "val.$vf 생성(교사 $f) GPU$g"
    CUDA_VISIBLE_DEVICES=$g python tools/teacher_v4/gen_v4.py --model $F/merged_$f --tokens $R/val${vf}_tokens.json --split val \
      --out $F/gen_val$vf.jsonl --batch 8 --max_vram_gb 30 >> $F/gen_val$vf.log 2>&1; local rc=$?; rm -f $F/claimed_gpu$g
    [ $rc = 0 ] || { log "val.$vf 생성 실패"; return 1; }
  fi
}
foldB(){ sft B && post B; }
foldA(){ while [ "$(verdict)" = NONE ]; do [ -f $R/STOP ] && return 1; sleep 300; done
         [ "$(verdict)" = PASS ] || { log "파일럿 FAIL → fold A 본 학습 안 함(§3.1)"; return 1; }
         log "파일럿 PASS → fold A 대기 시작"; sft A && post A; }
log "대기 실행기 시작 pid $$"
foldB & pb=$!
foldA & pa=$!
wait $pb; rb=$?; wait $pa; ra=$?
if [ $rb = 0 ] && [ $ra = 0 ] && grep -q "생성 끝" $F/gen_valA.log && grep -q "생성 끝" $F/gen_valB.log; then
  cat $F/gen_valA.jsonl $F/gen_valB.jsonl > $F/gen_val_all.jsonl
  log "val 판정(1 회, CPU)"; CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 python tools/teacher_v4/score_v4.py --gen $F/gen_val_all.jsonl --split val --tag full_val >> $F/judge.log 2>&1
  log "val 판정 끝 $(tail -1 $F/judge.log | cut -c1-400)"
  echo "- $(date '+%Y-%m-%d %H:%M') 교사 v4 val 판정 끝: $(tail -1 $F/judge.log | cut -c1-300) (results/teacher_v4_20261203/judge_full_val.json)" >> TODO.md
else
  log "본 학습 종료(판정 없음) foldB rc=$rb foldA rc=$ra"
fi
