#!/bin/bash
# 수정(2026-11-17): safe-reward GRPO 시드 1(full_s1) 안전 판정 채점기 — 신규 스크립트. 사용자 허가: GPU0·1·3(GPU2 금지), 프로세스당 워커 ≤ 10, 합 ≤ 24.
#   특징 덤프(같은 창: 보류 0..4999 + 학습 5000..34999, 같은 결정적 설정) 3 조각 병렬 → 라벨 채점(워커 12) → x 헤드 학습 → 규칙 A 보정 분할 선택
#   → 보류 평가 1 회(보고 전용, 결정에 쓰지 않음) → S1_SAFETY_DONE.
set -uo pipefail
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1
export HIPAD_DAF_DETERMINISTIC=1
O=results/navsim_safety_scorer_safe_s1_20261117
mkdir -p $O
L=$O/chain.log
log() { echo "[$(date '+%F %T')] $*" >> $L; }
CFG=configs/navsim/v2_teacher/stage2/test_e3_nuim_gtfilt_vz0_b32.py
CK=results/grpo_navsim_safe_20261116/runs/full_s1/final_ema.pth
HO=results/navsim_headroom_20261116/tokens_5000.npz
T="python tools/navsim/headroom/dump_eval_features.py $CFG $CK --heldout-tokens $HO --workers 7"
( export CUDA_VISIBLE_DEVICES=0 HIPAD_ALLOW_GPU0=1; $T --out $O/heldout_0_5000 --start 0 --count 5000 && $T --out $O/train_5000_11667 --start 5000 --count 6667 ) > $O/shard_g0.log 2>&1 &
PA=$!
( export CUDA_VISIBLE_DEVICES=1 HEADROOM_ALLOW_GPU=1; $T --out $O/train_11667_23334 --start 11667 --count 11667 ) > $O/shard_g1.log 2>&1 &
PB=$!
( export CUDA_VISIBLE_DEVICES=3 HEADROOM_ALLOW_GPU=3; $T --out $O/train_23334_35000 --start 23334 --count 11666 ) > $O/shard_g3.log 2>&1 &
PC=$!
wait $PA; RA=$?; wait $PB; RB=$?; wait $PC; RC=$?
log "DUMP_DONE g0=$RA g1=$RB g3=$RC"
D="heldout_0_5000 train_5000_11667 train_11667_23334 train_23334_35000"
for d in $D; do [ -f $O/$d/DONE ] || { log "$d DONE 없음 — 중단"; echo S1_SAFETY_FAILED >> $L; exit 1; }; done
source scripts/navsim/navsim_env.sh
for d in $D; do
  [ -f $O/$d/score/scores.npz ] && continue
  $NAVSIM_PY tools/navsim/headroom/score_modes.py --modes $O/$d/modes.npz --out $O/$d/score --workers 12 > $O/$d.score.log 2>&1 \
    || { log "채점 실패 $d"; echo S1_SAFETY_FAILED >> $L; exit 1; }
done
log "LABELS_DONE"
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1
export CUDA_VISIBLE_DEVICES=""
H=$O/heads_x
python tools/navsim/safety_scorer/train_heads.py --extra --threads 12 --train $O/train_5000_11667 $O/train_11667_23334 $O/train_23334_35000 \
    --out $H > $O/heads_x_train.log 2>&1 || { log "헤드 학습 실패"; echo S1_SAFETY_FAILED >> $L; exit 1; }
python tools/navsim/safety_scorer/rule_search.py --heads x=$H/heads.pt --only-rule A --out $O/rule_search_x_A > $O/rule_search_x_A.log 2>&1 \
    || { log "rule_search 실패"; echo S1_SAFETY_FAILED >> $L; exit 1; }
python - <<PY || { log "규칙 없음/추출 실패"; echo S1_SAFETY_FAILED >> $L; exit 1; }
import json
c = json.load(open("$O/rule_search_x_A/rule_search.json"))["summary"]["chosen"]
assert c is not None, "가능한 규칙 없음"
json.dump(dict(rule=c["rule"], params=c["params"], calib=c), open("$O/rule_chosen.json", "w"), indent=1, ensure_ascii=False)
PY
log "규칙: $(tr -d '\n' < $O/rule_chosen.json | cut -c1-160)"
[ -f $O/eval_heldout.json ] || python tools/navsim/safety_scorer/eval_heldout.py --heads $H/heads.pt --heldout $O/heldout_0_5000 \
    --rule-json $O/rule_chosen.json --gate safe --out $O/eval_heldout.json > $O/eval_heldout.log 2>&1 || log "보류 평가 실패(보고 전용)"
echo S1_SAFETY_DONE >> $L
