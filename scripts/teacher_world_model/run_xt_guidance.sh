#!/usr/bin/env bash
# 수정(2026-11-26): 사용자 지시 "이 내용 진행하자" — (iii) x_t 유도 재추론 관문(docs/diffusion_world_model_2b_plan_20261126.md §3.4 (b)). 새 파일.
# GPU0(다른 에이전트와 공유, 여유 ≥ 30 GB 일 때만 시작). GPU1·2 금지. 1 단계 = 오라클 시드 0 η 3/10/30 → η 선택 → 2 단계 = 시드 1·2 × 오라클·교사.
set -uo pipefail
source /home1/irteam/data-vol1/hipad_env.sh
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
export PYTHONPATH=. HIPAD_DAF_DETERMINISTIC=1 CUDA_VISIBLE_DEVICES=0 HIPAD_ALLOW_GPU0=1
O=results/teacher_world_model_20261126/xt_guidance
mkdir -p $O
LOG=$O/run.log
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $LOG; }
wait_gpu0() {
    while :; do
        used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0)
        [ "$used" -lt 110000 ] && return 0   # H200 141 GB 중 30 GB 이상 여유
        sleep 60
    done
}
run() {  # $1 seed $2 arm $3 eta
    local d=$O/s$1_$2_eta$3
    if [ ! -f $d/dump.pt ]; then
        wait_gpu0
        log "재추론 시작 $d"
        python tools/teacher_world_model/xt_guidance_dump.py dump --seed $1 --arm $2 --eta $3 --out $d >> $d.log 2>&1 || { log "실패 $d"; exit 1; }
    fi
    CUDA_VISIBLE_DEVICES= python tools/teacher_world_model/xt_guidance_dump.py score --seed $1 --guided $d >> $d.log 2>&1 || { log "채점 실패 $d"; exit 1; }
    log "채점 $d: $(cut -c1-400 $d/score.json | tr -d '\n ' | cut -c1-400)"
}
for e in 3 10 30; do run 0 oracle $e; done
ETA=$(python - <<'EOF'
import json
O = "results/teacher_world_model_20261126/xt_guidance"
c = []
for e in (3, 10, 30):
    r = json.load(open(f"{O}/s0_oracle_eta{e}/score.json"))
    if r["d_mode_l2"] <= 0.05:
        c.append((r["d_mode_col"], r["d_mode_col_ci95"][1], e))
c = [x for x in c if x[1] < 0]
print(min(c)[2] if c else "STOP")
EOF
)
log "1 단계 선택 η = $ETA"
if [ "$ETA" = "STOP" ]; then log "오라클 시드 0 에서 모드 충돌률 Δ 상한 < 0 인 η 없음 — 사전 등록대로 중단"; exit 0; fi
for s in 1 2; do for arm in oracle teacher; do run $s $arm $ETA; done; done
log "2 단계 완료"
