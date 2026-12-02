#!/bin/bash
# 수정(2026-11-26 15:4x): v2e = v2d 에서 S 단계만 바꿈 — main 결정(시험판 우선)으로 B 를 멈췄고 B 재기동은 migrate_sft_b_v2.py 가 맡는다.
#   S 단계: 투기 학습을 띄우지 않고 A·B 의 final/done.json 을 기다린다. 학습 프로세스·B 감시기가 모두 없는데 done 이 없으면 멈추고 보고.
#   (v2d 는 A 가 끝나면 B 를 GPU3 에 직접 띄우거나 GPU3 사용 > 90 GB 면 종료했을 것 — 감시기와 겹치지 않게 제거.)
# 수정(2026-11-26 15:4x): v2d = v2c 에서 GPU0 칸 3→2 만 바꿈(작업자 26 GB × 2 = 52 ≤ main 에 알린 GPU0 예약 60 GB). 원 머리말(v2c):
# 수정(2026-11-26 15:3x): 검토 2 반영 사본 v2c — v2b 는 S 단계 대기 중 멈추고 이 사본으로 이어 감.
#   반영: NEED_GB 16→26(벤치 w1b48 torch 최대 21.1 GB + 여유), GPU3 칸 3→5, 배치 48 유지(w2b48 조각 = 단일 작업자 96/96 동일, b96 은 287/288 → 배치는 바꾸지 않음),
#   생성 전 18 층 은닉 동치 점검(check_cache_equiv, 8 행) 통과 필수.
# 수정(2026-11-26): 검토 1 반영 사본(원본 run_wm_full_v2.sh 는 S 단계 실행 중에 멈추고 이 사본으로 이어 감 — 원본의 학습 프로세스가 끝나기를 기다림).
#   반영: 투기분 sha 재확인, 판정 불가(종료 3) 처리, v1·W 는 data/ 그대로, v1·WA 는 답이 data/ 와 같은지 확인.
# 원 머리말: 사용자 결정 "통합 본 교사(PCG v2 + W 접미사)" + "VRAM 최대·단축" + "판정 전 투기적 시작 허용(쓸지는 §8.2 규칙)" — 새 파일.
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
SLOTS3=${SLOTS3:-5}; SLOTS0=${SLOTS0:-2}; GEN_BATCH=${GEN_BATCH:-48}; NEED_GB=${NEED_GB:-26}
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
# S) 투기 학습(통합 v2, 조건 없음) — 원본 드라이버가 띄운 학습이 아직 돌면 끝나기를 기다린다(같은 폴더에 두 번 띄우지 않음)
[ -f $O/spec_v2W.sha ] || { log "투기 자료 해시 기록 없음 — 멈춤"; exit 1; }
while ! { [ -f $O/spec_v2W_A/final/done.json ] && [ -f $O/spec_v2W_B/final/done.json ]; }; do
  if ! pgrep -f "train_wm_sft.py --data $O/data_v2/train_" > /dev/null && ! pgrep -f "migrate_sft_b_v2.py" > /dev/null; then
    sleep 60   # 감시기가 막 띄우는 사이 경합 방지 — 다시 확인
    if ! pgrep -f "train_wm_sft.py --data $O/data_v2/train_" > /dev/null && ! pgrep -f "migrate_sft_b_v2.py" > /dev/null \
       && ! { [ -f $O/spec_v2W_A/final/done.json ] && [ -f $O/spec_v2W_B/final/done.json ]; }; then
      log "투기 학습 프로세스·B 감시기 모두 없는데 완료 표시 없음 — 멈춤·보고"; exit 1
    fi
  fi
  sleep 300
done
log "투기 학습 끝"
# D) 판정
while :; do python $T/wm_full/decide_wm_full.py > $O/decide.log 2>&1; rc=$?; [ $rc = 0 ] && break
  [ $rc = 3 ] && { log "판정 불가: $(cat $O/decide.log) — 멈춤·보고(불통과로 적지 않음)"; exit 1; }
  [ $rc != 2 ] && { log "판정 스크립트 오류: $(tail -2 $O/decide.log)"; exit 1; }; sleep 600; done
log "판정: $(cat $O/decision.json | tr -d '\n')"
PASS=$(python -c "import json;print(int(json.load(open('$O/decision.json'))['PASS']))")
[ "$PASS" = 1 ] || { log "사용 규칙 불통과 — 본 교사 쓰지 않음(투기분 버림). 원인 보고."; exit 0; }
FMT=$(python -c "import json;print(json.load(open('$O/decision.json'))['fmt'])")
WA=$(python -c "import json;print(int(json.load(open('$O/decision.json'))['wa']))")
if [ "$FMT" = v2 ]; then D=$O/data_v2
elif [ "$WA" = 0 ]; then D=$O/data   # §8.2: W 가 검증한 v1 줄 형식 자료 그대로
else D=$O/data_v1wa
  [ -f $D/stats.json ] || CUDA_VISIBLE_DEVICES= python $T/wm_full/gen_wm_full_data.py --fmt v1 --wa --tok_every 1 --out $D || { log "v1 자료 실패"; exit 1; }
  for F in A B; do for x in train_$F hold_$F gen_$F; do cmp -s $D/$x.jsonl $O/data/$x.jsonl || { log "data_v1wa/$x ≠ data/$x — 멈춤"; exit 1; }; done; done
fi
SFX=""; GN=gen; [ "$WA" = 1 ] && { SFX=_WA; GN=gen_WAdrop; }
if [ "$FMT" = v2 ] && [ "$WA" = 0 ] && (cd $O && sha256sum -c --quiet spec_v2W.sha); then
  RUN=spec_v2W; log "투기 학습을 그대로 쓴다(형식 v2, 조건 없음, 자료 해시 재확인 통과)"
else RUN=final_${FMT}$( [ "$WA" = 1 ] && echo WA || echo W ); log "투기분과 다른 결정 → $RUN 학습(투기분 버림)"
  g0=3; [ "$(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits -i 0 | awk -F, '{print $2-$1}')" -gt 60000 ] && ! pgrep -f "run_pilot_v2.sh|dn_gate" > /dev/null && g0=0
  train_pair $D "$SFX" $RUN 3 $g0
fi
MAXNEW=$(python -c "import json;print(json.load(open('$D/stats.json'))['max_new_tokens'])")
RG=$(python -c "print('_WAdrop' if $WA else '')")
# G0) 18 층 은닉 동치 점검(본 교사 A, 8 행, GPU3)
EQ=$O/equiv_$RUN; mkdir -p $EQ/stage
CUDA_VISIBLE_DEVICES=3 python $T/wm_full/gen_wm_cache.py --run $O/${RUN}_A --rows $D/gen_A$RG.jsonl --out $EQ/gen.jsonl --limit 8 --batch 8 \
    --max_new_tokens $MAXNEW --stage_dir $EQ/stage --fmt $FMT > $EQ/gen.log 2>&1 || { log "동치 점검용 생성 실패 — $EQ/gen.log"; exit 1; }
CUDA_VISIBLE_DEVICES=3 python $T/wm_full/check_cache_equiv.py --run $O/${RUN}_A --rows $D/gen_A$RG.jsonl --gen $EQ/gen.jsonl --stage $EQ/stage \
    --fmt $FMT --n 8 > $EQ/equiv.log 2>&1 || { log "18 층 은닉 동치 점검 불통과 — $EQ/equiv.log"; exit 1; }
log "동치 점검 통과: $(tail -1 $EQ/equiv.log | cut -c1-200)"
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
