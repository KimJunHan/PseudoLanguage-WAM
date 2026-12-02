#!/bin/bash
# 수정(2026-11-26): 사용자 결정 "통합 본 교사(PCG v2 + W 접미사)" + "VRAM 최대·단축" + "판정 전 투기적 시작 허용(쓸지는 §8.2 규칙)" — 새 파일.
#   docs/diffusion_world_model_2b_plan_20261126.md §8. 단계:
#   S) 투기 학습: 통합 v2·W(조건 없음) 교사 A·B 를 GPU3 에서 동시에(사전 시험과 같은 설정·배치).
#   D) 판정 대기 → decide_wm_full.py(§8.2). 불통과면 멈춤(투기분 버림). 형식·WA 가 투기분과 다르면 그 자료로 다시 학습(GPU3 + 빈 GPU0).
#   G) 생성 + 18 층 물체 토큰(sched_gen.py: GPU3 여러 칸, GPU0 은 DN·PCG v2 가 끝난 뒤, DEVICE_LOST 자체 중지).
#   C) 조립·검증(assemble_wm_cache.py) → _VERIFIED.json(학생 체인 기동 조건).
#   사용: setsid nohup bash scripts/teacher_world_model/run_wm_full_v2.sh >> results/teacher_world_model_20261126/wm_full/run_v2.log 2>&1 &
set -u
source /home1/irteam/data-vol1/hipad_env.sh
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
export PYTHONPATH=. TOKENIZERS_PARALLELISM=false CUDA_DEVICE_ORDER=PCI_BUS_ID
O=results/teacher_world_model_20261126/wm_full; T=tools/teacher_world_model
SLOTS3=${SLOTS3:-3}; SLOTS0=${SLOTS0:-3}; GEN_BATCH=${GEN_BATCH:-48}; NEED_GB=${NEED_GB:-16}
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
train_pair() {  # $1 자료 폴더 $2 학습 파일 접미사('' 또는 _WA) $3 실행 이름 접두사 $4 GPU(A) $5 GPU(B)
  local pids=()
  for F in A B; do
    local run=$O/$3_$F; local g=$4; [ $F = B ] && g=$5
    [ -f $run/final/done.json ] && { log "$run 학습 완료돼 있음"; continue; }
    log "학습 시작 $run (GPU$g, 자료 $1/train_$F$2.jsonl)"
    CUDA_VISIBLE_DEVICES=$g python $T/wm_pilot/train_wm_sft.py --data $1/train_$F$2.jsonl --out $run --workers 8 --save_every 500 \
        $( [ -f $run/latest/state.pt ] && echo --resume ) >> $run.train.log 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait $p || { log "학습 실패 — 로그 $O/$3_*.train.log"; exit 1; }; done
}
# 0) 자료·형식 점검
python $T/wm_full/check_format_wm_v2.py > $O/data_v2/check_format.log 2>&1 || { log "통합 형식 점검 실패 — 멈춤"; exit 1; }
log "형식 점검 PASS"
# S) 투기 학습(통합 v2, 조건 없음)
[ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 3)" -gt 90000 ] && { log "GPU3 여유 부족 — 시작 안 함"; exit 1; }
train_pair $O/data_v2 "" spec_v2W 3 3
log "투기 학습 끝"
# D) 판정
while :; do python $T/wm_full/decide_wm_full.py > /dev/null 2>&1; rc=$?; [ $rc = 0 ] && break; [ $rc != 2 ] && { log "판정 스크립트 오류"; exit 1; }; sleep 600; done
log "판정: $(cat $O/decision.json | tr -d '\n')"
PASS=$(python -c "import json;print(int(json.load(open('$O/decision.json'))['PASS']))")
[ "$PASS" = 1 ] || { log "사용 규칙 불통과 — 본 교사 쓰지 않음(투기분 버림). 원인 보고."; exit 0; }
FMT=$(python -c "import json;print(json.load(open('$O/decision.json'))['fmt'])")
WA=$(python -c "import json;print(int(json.load(open('$O/decision.json'))['wa']))")
if [ "$FMT" = v2 ]; then D=$O/data_v2; else D=$O/data_v1wa
  [ -f $D/stats.json ] || CUDA_VISIBLE_DEVICES= python $T/wm_full/gen_wm_full_data.py --fmt v1 --wa --tok_every 1 --out $D || { log "v1 자료 실패"; exit 1; }
fi
SFX=""; GN=gen; [ "$WA" = 1 ] && { SFX=_WA; GN=gen_WAdrop; }
if [ "$FMT" = v2 ] && [ "$WA" = 0 ]; then RUN=spec_v2W; log "투기 학습을 그대로 쓴다(형식 v2, 조건 없음)"
else RUN=final_${FMT}$( [ "$WA" = 1 ] && echo WA || echo W ); log "투기분과 다른 결정 → $RUN 학습(투기분 버림)"
  g0=3; [ "$(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits -i 0 | awk -F, '{print $2-$1}')" -gt 60000 ] && ! pgrep -f "run_pilot_v2.sh|dn_gate" > /dev/null && g0=0
  train_pair $D "$SFX" $RUN 3 $g0
fi
MAXNEW=$(python -c "import json;print(json.load(open('$D/stats.json'))['max_new_tokens'])")
RG=$(python -c "print('_WAdrop' if $WA else '')")
# G) 생성 + 물체 토큰
python $T/wm_full/sched_gen.py --runs $O/${RUN}_A $O/${RUN}_B --rows $D/gen_A$RG.jsonl $D/gen_B$RG.jsonl --fmt $FMT \
    --max_new_tokens $MAXNEW --batch $GEN_BATCH --slots3 $SLOTS3 --slots0 $SLOTS0 --need_gb $NEED_GB --log_dir $O/sched_$RUN \
    || { log "생성 분배기 실패/중지 — $O/sched_$RUN/sched.log"; exit 1; }
python - <<PY || { log "생성 상한 도달 > 15 % — 조립 전 멈춤"; exit 1; }
import json, glob, sys
for T in "AB":
    rows = [json.loads(l) for f in glob.glob("$O/${RUN}_" + T + "/gen/shard_*.jsonl") for l in open(f)]
    hm = sum(bool(r["hit_max"]) for r in rows) / max(1, len(rows)); print(T, len(rows), round(hm, 4))
    if hm > 0.15: sys.exit(1)
PY
# C) 조립·검증
CUDA_VISIBLE_DEVICES= python $T/wm_full/assemble_wm_cache.py --data $D --gen_name $GN --runs $O/${RUN}_A $O/${RUN}_B --fmt $FMT \
    --decision $O/decision.json > $O/assemble.log 2>&1 || { log "조립·검증 실패 — $O/assemble.log"; exit 1; }
log "캐시 완료·검증: $(tail -1 $O/assemble.log | cut -c1-300)"
