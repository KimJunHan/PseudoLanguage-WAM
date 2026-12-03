#!/bin/bash
# 수정(2026-12-03 19시): 교사 v4 본 학습 관리기 — 사용자 "EP를 멈추고 v4에 GPU 배정하자". 대기 실행기(run_full_v4_waiter)를 대체. 사본으로 실행.
#  - fold A 본 SFT 를 파일럿 판정 전에 바로 시작(GPU 인자 GA, 기본 3). fold B 는 이미 대기 실행기가 띄운 프로세스(pid 인자 PB)를 그대로 감시만 한다.
#  - 파일럿 판정 FAIL → 두 fold 모두 중지·폐기(_discarded), 본 판정 없음(사전 등록 §3.1).
#  - 두 SFT 끝(final/adapter_config.json) ∧ 파일럿 PASS → 병합 → val 생성(A→val.B, B→val.A) → val 1 회 판정(§3.2).
set -uo pipefail
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HIPAD_ALLOW_GPU0=1
R=results/teacher_v4_20261203; F=$R/full; J=$R/judge_pilotA_E1000.json
GA=${GA:-3}; PB=${PB:?fold B pid}
log(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $F/run.log; }
verdict(){ [ -f $J ] || { echo NONE; return; }; python -c "import json;print('PASS' if json.load(open('$J'))['verdict']['PASS'] else 'FAIL')"; }
discard(){ local f=$1 p=$2
  kill -0 $p 2>/dev/null && { kill $p; while kill -0 $p 2>/dev/null; do sleep 5; done; }
  [ -d $F/sft_$f ] && mv $F/sft_$f $F/sft_${f}_discarded_$(date +%m%d%H%M); }
log "관리기 시작 pid $$ (대기 실행기 대체; fold B pid $PB 감시, fold A GPU$GA)"
PA=""
if [ ! -f $F/sft_A/final/adapter_config.json ]; then
  echo $GA > $F/sft_A.gpu
  CUDA_VISIBLE_DEVICES=$GA python tools/teacher_v4/sft_v4.py --fold A --data_dir data/vla_teacher/v4 \
    --base results/vla_teacher/merged_foldA_qa --max_answer_tokens 1400 --batch 1 --accum 16 --epochs 1 \
    --system data --prev on --max_vram_gb 38 --holdout_every 100000 --save_every 50 --workers 6 --seed 0 \
    --out $F/sft_A $([ -f $F/sft_A/latest/trainer_state.pt ] && echo --resume) >> $F/sft_A.log 2>&1 &
  PA=$!; echo $PA > $F/sft_A.pid; log "SFT A 시작 GPU$GA pid $PA"
fi
while true; do
  [ -f $R/STOP ] && { log STOP; exit 0; }
  v=$(verdict)
  if [ "$v" = FAIL ]; then log "파일럿 FAIL → fold A·B 중지·폐기"; discard A "${PA:-0}"; discard B $PB; exit 0; fi
  a=0; b=0
  [ -f $F/sft_A/final/adapter_config.json ] && a=1
  [ -f $F/sft_B/final/adapter_config.json ] && b=1
  if [ -n "$PA" ] && ! kill -0 $PA 2>/dev/null && [ $a = 0 ]; then log "SFT A 비정상 종료(final 없음) — 확인 필요"; exit 1; fi
  if ! kill -0 $PB 2>/dev/null && [ $b = 0 ]; then log "SFT B 비정상 종료(final 없음) — 확인 필요"; exit 1; fi
  [ $a = 1 ] && [ ! -f $F/sft_A/DONE ] && { touch $F/sft_A/DONE; log "SFT A 끝"; }
  [ $b = 1 ] && [ ! -f $F/sft_B/DONE ] && { touch $F/sft_B/DONE; rm -f $F/claimed_gpu2; log "SFT B 끝"; }
  [ $a = 1 ] && [ $b = 1 ] && [ "$v" = PASS ] && break
  sleep 120
done
gen(){ local f=$1 g=$2 vf
  vf=$([ $f = A ] && echo B || echo A)
  [ -f $F/merged_$f/config.json ] || { log "병합 $f(CPU)"; CUDA_VISIBLE_DEVICES="" python tools/vla_teacher_v3/merge_v3.py --adapter $F/sft_$f/final --out $F/merged_$f >> $F/merge_$f.log 2>&1 || return 1; }
  grep -q "생성 끝" $F/gen_val$vf.log 2>/dev/null && return 0
  log "val.$vf 생성(교사 $f) GPU$g"
  CUDA_VISIBLE_DEVICES=$g python tools/teacher_v4/gen_v4.py --model $F/merged_$f --tokens $R/val${vf}_tokens.json --split val \
    --out $F/gen_val$vf.jsonl --batch 8 --max_vram_gb 30 >> $F/gen_val$vf.log 2>&1
}
gen A $GA & ga=$!; gen B 2 & gb=$!
wait $ga; ra=$?; wait $gb; rb=$?
[ $ra = 0 ] && [ $rb = 0 ] || { log "val 생성 실패 A=$ra B=$rb"; exit 1; }
cat $F/gen_valA.jsonl $F/gen_valB.jsonl > $F/gen_val_all.jsonl
log "val 판정(1 회, CPU)"; CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 python tools/teacher_v4/score_v4.py --gen $F/gen_val_all.jsonl --split val --tag full_val >> $F/judge.log 2>&1
log "val 판정 끝 $(tail -1 $F/judge.log | cut -c1-400)"
echo "- $(date '+%Y-%m-%d %H:%M') 교사 v4 val 판정 끝: $(tail -1 $F/judge.log | cut -c1-300) (results/teacher_v4_20261203/judge_full_val.json)" >> TODO.md
