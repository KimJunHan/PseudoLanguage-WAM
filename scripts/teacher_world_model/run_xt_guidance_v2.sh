#!/usr/bin/env bash
# 수정(2026-11-26): 독립 검토 반영 사본(run_xt_guidance.sh 는 실행 중이던 원본이라 고치지 않고 멈춘 뒤 이 사본으로 이어 감).
#   바뀐 점: (1) 시드 1·2 재현 확인(--arm none 40 표본, 기준 기록과 차 0 아니면 멈춤) (2) η 선택에 스모크 거부·빈 값 거부
#   (3) 2 단계 판정 자동 계산(verdict.json). 규칙 = docs/diffusion_world_model_2b_plan_20261126.md §3.4 (b).
set -uo pipefail
source /home1/irteam/data-vol1/hipad_env.sh
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
export PYTHONPATH=. HIPAD_DAF_DETERMINISTIC=1 CUDA_VISIBLE_DEVICES=0 HIPAD_ALLOW_GPU0=1
O=results/teacher_world_model_20261126/xt_guidance
LOG=$O/run.log
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $LOG; }
while pgrep -f "xt_guidance_dump.py dump" > /dev/null; do sleep 30; done   # 멈춘 원본이 남긴 재추론이 끝나기를 기다림
wait_gpu0() { while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0)" -ge 110000 ]; do sleep 60; done; }
run() {  # $1 seed $2 arm $3 eta [$4 max_samples]
    local ms=${4:-0}; local d=$O/s$1_$2_eta$3$( [ "$ms" != 0 ] && echo _smoke$ms )
    if [ ! -f $d/dump.pt ]; then
        wait_gpu0; log "재추론 시작 $d"
        python tools/teacher_world_model/xt_guidance_dump.py dump --seed $1 --arm $2 --eta $3 --out $d --max_samples $ms >> $d.log 2>&1 || { log "실패 $d"; exit 1; }
    fi
    if [ ! -f $d/score.json ]; then
        CUDA_VISIBLE_DEVICES= python tools/teacher_world_model/xt_guidance_dump.py score --seed $1 --guided $d >> $d.log 2>&1 || { log "채점 실패 $d"; exit 1; }
    fi
    log "채점 $d: $(tr -d '\n ' < $d/score.json | cut -c1-400)"
}
for e in 3 10 30; do run 0 oracle $e; done
ETA=$(python - <<'EOF'
import json, sys
O = "results/teacher_world_model_20261126/xt_guidance"
c = []
for e in (3, 10, 30):
    r = json.load(open(f"{O}/s0_oracle_eta{e}/score.json"))
    if r["smoke"]:
        sys.exit("스모크 기록으로 선택 불가")
    if r["d_mode_l2"] <= 0.05 and r["d_mode_col_ci95"][1] < 0:
        c.append((r["d_mode_col"], e))
print(min(c)[1] if c else "STOP")
EOF
)
[ -z "$ETA" ] && { log "η 선택 실패(빈 값) — 멈춤"; exit 1; }
log "1 단계 선택 η = $ETA"
[ "$ETA" = "STOP" ] && { log "오라클 시드 0 에서 모드 충돌률 Δ 상한 < 0 인 η 없음 — 사전 등록대로 중단"; exit 0; }
for s in 1 2; do
    run $s none 0 40
    python -c "import json,sys; r=json.load(open('$O/s${s}_none_eta0_smoke40/score.json')); sys.exit(0 if r['max_abs_reg_diff']==0 else 1)" \
        || { log "시드 $s 재현 실패(기준 기록과 다름) — 멈춤"; exit 1; }
    for arm in oracle teacher; do run $s $arm $ETA; done
done
python - "$ETA" <<'EOF' | tee -a $LOG
import json, sys
O = "results/teacher_world_model_20261126/xt_guidance"; e = sys.argv[1]
out = {}
for arm in ("oracle", "teacher"):
    rs = [json.load(open(f"{O}/s{s}_{arm}_eta{e}/score.json")) for s in (1, 2)]
    assert not any(r["smoke"] for r in rs)
    c1 = all(r["d_mode_col_ci95"][1] < 0 for r in rs)
    dl2 = sum(r["dL2"] for r in rs) / 2; dcol = sum(r["dcol"] for r in rs) / 2
    out[arm] = dict(eta=float(e), mode_col_down_both=c1, mean_dL2=dl2, mean_dcol=dcol, PASS=bool(c1 and dl2 <= 0.002 and dcol <= 0))
json.dump(out, open(f"{O}/verdict.json", "w"), indent=1)
print("판정", json.dumps(out, ensure_ascii=False))
EOF
log "2 단계 완료"
