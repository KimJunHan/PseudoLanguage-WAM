#!/bin/bash
# 수정(2026-11-26): 사용자 승인 "교사 전체 SFT + 세계 모델 형식 재캐시 진행"(조건: W 사전 시험 사전 등록 규칙 통과) — 새 파일.
#   docs/diffusion_world_model_2b_plan_20261126.md §7(검토 반영: 사전 시험 프로세스 검사 좁힘, 판정 파일 오류와 불통과 구분, 생성 hit_max 검사). 순서: (대기) 사전 시험 W 판정 → 사전 시험 종료 → 교사 A·B SFT → 교사 A·B 전 표본 생성.
#   W 불통과면 아무것도 기동하지 않고 끝난다(원인 보고는 사람이 eval_W_only.json 으로). 은닉 상태 재캐시(추출)는 별도 단계(§7.3) — 여기서 하지 않는다.
#   사용: setsid nohup bash scripts/teacher_world_model/run_wm_full.sh >> results/teacher_world_model_20261126/wm_full/run.log 2>&1 &
set -u
source /home1/irteam/data-vol1/hipad_env.sh
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
export PYTHONPATH=. TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=3
P=results/teacher_world_model_20261126/wm_pilot
O=results/teacher_world_model_20261126/wm_full; D=$O/data; T=tools/teacher_world_model/wm_pilot
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
pilot_alive() { pgrep -f "^bash scripts/teacher_world_model/run_wm_pilot.sh" > /dev/null; }   # 검토: 띄운 껍데기 bash -c 는 잡지 않게
[ -f $D/stats.json ] || { log "자료 없음($D/stats.json) — gen_wm_full_data.py 먼저"; exit 1; }
# 1) W 판정 대기(사전 시험 채점이 실패해 판정 파일이 영영 없으면 사전 시험 프로세스가 끝난 것으로 알아챈다)
while [ ! -f $P/eval_W_only.json ]; do
    pilot_alive || { log "사전 시험이 W 판정 없이 끝남 — 기동 안 함"; exit 1; }
    sleep 300
done
sleep 60   # 판정 파일 쓰기가 끝나도록(eval_wm.py 는 원자적 쓰기가 아님)
python - <<'PY'
import json, sys
try:
    v = json.load(open("results/teacher_world_model_20261126/wm_pilot/eval_W_only.json"))["verdict_W"]
    ok = bool(v["PASS"])
except Exception as e:   # 읽기 오류는 판정이 아니다 — 불통과로 기록하지 않는다
    print("판정 파일 읽기 오류", repr(e)); sys.exit(2)
print("W 판정", json.dumps(v, ensure_ascii=False)); sys.exit(0 if ok else 1)
PY
rc=$?
[ $rc = 2 ] && { log "W 판정 파일 읽기 오류 — 멈춤(판정 아님, 사람 확인)"; exit 1; }
[ $rc = 1 ] && { log "W 불통과 — 전체 SFT 기동 안 함(사전 등록 규칙). 원인은 eval_W_only.json 으로 보고"; exit 0; }
log "W 통과 — 사전 시험(WA 포함) 종료 대기"
while pilot_alive; do sleep 300; done
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 3)
[ "$used" -gt 20000 ] && { log "GPU3 사용 중 ${used} MiB — 시작 안 함"; exit 1; }
MAXNEW=$(python -c "import json;print(json.load(open('$D/stats.json'))['max_new_tokens'])")
train() {  # $1 fold
  [ -f $O/teacher_$1/final/done.json ] && { log "교사 $1 학습 완료돼 있음"; return 0; }
  log "교사 $1 학습 시작"
  python $T/train_wm_sft.py --data $D/train_$1.jsonl --out $O/teacher_$1 --workers 8 --save_every 500 \
      $( [ -f $O/teacher_$1/latest/state.pt ] && echo --resume ) || { log "교사 $1 학습 실패"; exit 1; }
}
gen() {  # $1 fold — 교사 $1 이 gen_$1(다른 fold 의 train + val) 을 생성
  log "교사 $1 생성 시작"
  python $T/gen_wm_fast.py --run $O/teacher_$1 --rows $D/gen_$1.jsonl --out $O/teacher_$1/gen_$1.jsonl --batch 48 \
      --max_new_tokens $MAXNEW || { log "교사 $1 생성 실패"; exit 1; }
}
train A; train B
gen A; gen B
python - <<'PY' || { log "생성 상한 도달 비율 > 15 %(사전 시험 보호 조건과 같음) — 캐시 추출 전 멈춤(상한·형식 원인 확인)"; exit 1; }
import json, sys
O = "results/teacher_world_model_20261126/wm_full"
for T in "AB":
    rows = [json.loads(l) for l in open(f"{O}/teacher_{T}/gen_{T}.jsonl")]
    hm = sum(bool(r.get("hit_max")) for r in rows) / len(rows)
    print(f"교사 {T}: 행 {len(rows)}, 상한 도달 {hm:.4f}")
    if hm > 0.15:
        sys.exit(1)
PY
log "전체 SFT·생성 완료 — 다음: 은닉 상태 재캐시(§7.3, 추출기 확정 뒤)"
