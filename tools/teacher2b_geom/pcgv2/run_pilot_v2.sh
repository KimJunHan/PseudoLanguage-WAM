#!/bin/bash
# 수정(2026-11-26): 사용자 지시(GPU0 에 넣을 수 있는 작업 진행) — 새 파일. PCG v2 형식 2B 시험판: 학습 → E 생성 → CPU 판정(사전 등록).
#   docs/teacher2b_geometry_options_20261126.md §5.2·§7. GPU0 만(DN 관문과 공유), GPU1·2·3 금지.
#   보호: 시작 전 GPU0 사용량 + 25 GB ≤ 140 GB, 단계 사이·학습/생성 중 60 s 마다 B2D fold A/B 로그에 새 VK_ERROR_DEVICE_LOST 가 생기면 즉시 중지.
#   중지: touch results/teacher2b_geom_20261126/pcgv2/STOP
#   본 교사(fold A·B·2 에폭)는 이 스크립트가 띄우지 않는다(통과해도 보고 뒤 사용자 승인).
set -u
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source /home1/irteam/data-vol1/hipad_env.sh
export PYTHONPATH=. TOKENIZERS_PARALLELISM=false CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 HIPAD_ALLOW_GPU0=1
R=results/teacher2b_geom_20261126/pcgv2; O=$R/q2b_v2; T=tools/teacher2b_geom/pcgv2
BASE=/home1/irteam/data-vol1/src/HiP-AD/ckpts/qwen2-vl-2b
mkdir -p $O
FOLDLOGS="results/b2d_closedloop_220_20261124/foldA_resume_20261126.log results/b2d_closedloop_220_20261124/foldB.log evaluation/b2d_grpo_full_s0_b2d220_foldA evaluation/b2d_grpo_full_s0_b2d220_foldB"
log() { echo "[$(date '+%F %T')] $*" | tee -a $R/run.log; }
devlost() { grep -rho --include="*.log" "VK_ERROR_DEVICE_LOST" $FOLDLOGS 2>/dev/null | wc -l; }   # 수정(검토 C3): 파일 수가 아닌 발생 수
DL0=$(devlost)
guard() {
  [ -f $R/STOP ] && { log "STOP 파일 → 중지"; pkill -P $$; exit 3; }
  local n; n=$(devlost)
  [ "$n" -gt "$DL0" ] && { log "B2D 로그에 새 VK_ERROR_DEVICE_LOST($DL0→$n) → 중지(GPU0 작업 정리)"; pkill -P $$; exit 4; }
  return 0
}
watch_pid() { while kill -0 $1 2>/dev/null; do sleep 60; guard; done; wait $1; }
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0)
[ $(( used / 1024 + 25 )) -gt 140 ] && { log "GPU0 사용 ${used} MiB + 25 GB > 140 GB — 시작 안 함"; exit 1; }
log "시작 (GPU0 사용 중 ${used} MiB, DEVICE_LOST 기준 파일 수 $DL0)"
guard
if [ ! -f $O/final/done.json ]; then
  log "학습 시작(1,632 step 예정)"
  python $T/train_pcg_sft_v2.py --base $BASE --out $O --sample_stride 3 --workers 8 --save_every 100 \
      $( [ -f $O/latest/state.pt ] && echo --resume ) >> $O/train.log 2>&1 &
  watch_pid $! || { log "학습 실패(로그 $O/train.log) → 중지"; exit 1; }
  log "학습 끝"
fi
guard
if [ ! -f $O/gen_eval.jsonl.cost.json ]; then
  log "E 생성 시작(22,896 캠 영상, 배치 48)"
  python $T/gen_pcg_fast_v2.py --run $O --out $O/gen_eval.jsonl --batch 48 >> $O/gen.log 2>&1 &
  watch_pid $! || { log "생성 실패(로그 $O/gen.log) → 중지"; exit 1; }
  log "생성 끝"
fi
export CUDA_VISIBLE_DEVICES=""
log "판정 1: 보호 조건(eval_pcg_v2)"
python $T/eval_pcg_v2.py --pcg $O/gen_eval.jsonl --out $O/eval.json > $O/eval.log 2>&1 || { log "채점 실패"; exit 1; }
python $T/loop_rootcause_v2.py --gen $O/gen_eval.jsonl --eval_rows $R/data/eval_trainsubB.jsonl --out $O/loop_v2.json > /dev/null 2>&1 || log "반복 진단 실패(보고만)"
python $T/count_diag_v2.py --out $O/count_diag.json > /dev/null 2>&1 || log "개수 진단 실패(보고만)"
G=$(python -c "import json;print(int(json.load(open('$O/eval.json'))['guards']['pass_']))")
log "판정 2: 기제 점검(올린 상자 참 비율 ≥ .60)"
python $T/confirm_rescore_v2.py mech > $R/mech.log 2>&1 || { log "기제 점검 실패"; exit 1; }
M=$(python -c "import json;print(int(json.load(open('$R/gateC_v2/mech_H1.json'))['PASS']))")
log "보호 조건 통과=$G, 기제 점검 통과=$M$( [ "$G" = "1" ] || echo ' (보호 조건 불통과 — 기제 점검 값은 판정 무효, 보고만)')"
if [ "$G" = "1" ] && [ "$M" = "1" ]; then
  log "판정 3: 관문 C 재실행(H1 선택)"
  python $T/confirm_rescore_v2.py select --workers 9 > $R/gateC_select.log 2>&1 || { log "관문 C 선택 실패"; exit 1; }
  C=$(python -c "import json;print(json.load(open('$R/gateC_v2/select_H1.json'))['chosen'])")
  if [ "$C" != "None" ]; then
    log "관문 C H2 확인(선택 $C, 층화 무작위 10 시드)"
    python $T/confirm_rescore_v2.py confirm --workers 15 > $R/gateC_confirm.log 2>&1 || { log "관문 C 확인 실패"; exit 1; }
  else
    log "관문 C: H1 에서 고른 후보 없음 → 불통과"
  fi
else
  log "보호 조건 또는 기제 점검 불통과 → 관문 C 판정 안 함(시험판 불통과)"
fi
log "완료 — 본 교사는 띄우지 않음(보고 뒤 승인)"
