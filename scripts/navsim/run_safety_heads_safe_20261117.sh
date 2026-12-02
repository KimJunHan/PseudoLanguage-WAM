#!/bin/bash
# 수정(2026-11-17): safe-reward 체크포인트 안전 판정 채점기 — 신규 스크립트(CPU 전용, 스레드 ≤ 12).
#   SAFE_SAFETY_ALL_DONE(특징 덤프 + 라벨 채점) 뒤: ① 확장 특징 헤드(x) 학습 ② 보정 분할에서 규칙 A 의 τ·δ 선택(기준: EP 하락 ≤ 0.5 ∧ 덮어쓰기 ≤ 10 %
#   중 EPDMS 최대) ③ 보류 5,000 창 단 한 번 평가(사전 등록 관문 safe) ④ gate.json, SAFE_HEADS_DONE.
set -uo pipefail
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
O=results/navsim_safety_scorer_safe_20261117
L=$O/heads_chain.log
log() { echo "[$(date '+%F %T')] $*" | tee -a $L; }
die() { log "중단: $*"; echo "SAFE_HEADS_FAILED" >> $L; exit 1; }
until grep -q "SAFE_SAFETY_ALL_DONE" $O/chain.log 2>/dev/null; do
  grep -q "채점 중단\|채점 실패" $O/chain.log 2>/dev/null && die "덤프·채점 체인 실패(chain.log)"
  pgrep -g 2530231 >/dev/null || { grep -q "SAFE_SAFETY_ALL_DONE" $O/chain.log || die "덤프 프로세스 그룹 2530231 종료, 완료 표식 없음"; }
  sleep 120
done
log "라벨 완료 확인 → 헤드 학습"
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1
export OMP_NUM_THREADS=12
H=$O/heads_x
[ -f $H/heads.pt ] || python tools/navsim/safety_scorer/train_heads.py --extra --threads 12 \
    --train $O/train_5000_17500 $O/train_17500_35000 --out $H > $O/heads_x_train.log 2>&1 || die "헤드 학습 실패"
log "규칙 A 보정 분할 선택"
python tools/navsim/safety_scorer/rule_search.py --heads x=$H/heads.pt --only-rule A --out $O/rule_search_x_A > $O/rule_search_x_A.log 2>&1 || die "rule_search 실패"
python - <<PY || die "규칙 추출 실패"
import json
s = json.load(open("$O/rule_search_x_A/rule_search.json"))["summary"]
c = s["chosen"]
if c is None:
    json.dump(dict(**{"pass": False}, reason="보정 분할에서 제약(EP 하락 ≤ 0.5, 덮어쓰기 ≤ 10 %)을 만족하는 규칙 A 없음"), open("$O/gate.json", "w"), indent=1, ensure_ascii=False)
    raise SystemExit(3)
json.dump(dict(rule=c["rule"], params=c["params"], calib=c), open("$O/rule_chosen.json", "w"), indent=1, ensure_ascii=False)
PY
rc=$?
if [ $rc = 3 ]; then log "가능한 규칙 없음 → gate.json"; echo SAFE_HEADS_DONE >> $L; exit 0; fi
log "보류 5,000 창 단 한 번 평가: $(cat $O/rule_chosen.json | tr -d '\n' | cut -c1-200)"
[ -f $O/eval_heldout.json ] && die "eval_heldout.json 이 이미 있다(두 번째 보류 평가 금지)"
python tools/navsim/safety_scorer/eval_heldout.py --heads $H/heads.pt --heldout $O/heldout_0_5000 --rule-json $O/rule_chosen.json \
    --gate safe --out $O/eval_heldout.json > $O/eval_heldout.log 2>&1 || die "보류 평가 실패"
python - <<PY
import json
d = json.load(open("$O/eval_heldout.json"))
g = dict(d["gate"], delta=d["delta"], delta_epdms_ci=d["delta_epdms_ci"], override_rate=d["override_rate"], overrides=d["overrides"],
         selected=d["selected"], filtered=d["filtered"], rule=d["rule"], gate_kind=d["gate_kind"])
json.dump(g, open("$O/gate.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(g, ensure_ascii=False))
PY
log "관문: $(python3 -c "import json;print(json.load(open('$O/gate.json'))['pass'])")"
echo SAFE_HEADS_DONE >> $L
