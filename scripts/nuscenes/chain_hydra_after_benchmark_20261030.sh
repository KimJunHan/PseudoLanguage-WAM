#!/bin/bash
# 수정(2026-10-29): 사용자 지시 "Hydra 내일 새벽 GPU1 에서 돌려보자" — 추론 시간 측정(run_benchmark_after_diag.sh)이 끝나면 GPU1 에서
#   ① 2단계 최종(selective Gaussian, 사내 서버 iter_35160) val 평가 다시(클라우드에 results.pkl 없음) → 계획 L2·충돌이 사내 서버 값
#      (dl/runs_ckpt/eval_stage2/planning_nusc.json)과 같은지 대조, 다르면 중단 → ② Hydra 방식 계획 점수 학습 전체(run_plan_scorer.sh).
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
export CUDA_VISIBLE_DEVICES=1
RUN=hipad_nusc_laq_v2_teacher_stage2
CFG=configs/nuscenes/v2_teacher/stage2/test.py
CK=/home1/irteam/data-vol1/dl/runs_ckpt/stage2_final/iter_35160.pth
E=evaluation/$RUN
REF=/home1/irteam/data-vol1/dl/runs_ckpt/eval_stage2/planning_nusc.json
while pgrep -f run_benchmark_after_diag.sh > /dev/null; do sleep 120; done
log "추론 시간 측정 종료 확인 → 2단계 최종 val 평가"
wait_gpu 20 "2단계 최종 val 평가"
run_eval "$CFG" "$CK" "$E" || die "2단계 최종 val 평가 실패"
$PY tools/eval_nusc_planning.py "$CFG" "$E/results.pkl" --out "$E/planning_nusc.json" || die "계획 평가 실패"
$PY - "$E/planning_nusc.json" "$REF" <<'PY' || die "계획 L2·충돌이 사내 서버 값과 다르다 — Hydra 진행 안 함"
import json, sys
a, b = (json.load(open(p)) for p in sys.argv[1:3])
diff = max(abs(a[m][h] - b[m][h]) for m in ("L2", "obj_box_col") for h in ("1s", "2s", "3s", "avg"))
print(f"클라우드 L2 avg {a['L2']['avg']:.4f} / 사내 {b['L2']['avg']:.4f}, 최대 차 {diff:.2e}, n_eval {a['n_eval']}/{b['n_eval']}")
sys.exit(0 if diff < 1e-3 and a["n_eval"] == b["n_eval"] else 1)
PY
log "계획 점수 학습(Hydra) 시작"
CKPT=$CK RESULTS=$E/results.pkl MIN_FREE_GB=20 bash scripts/nuscenes/run_plan_scorer.sh $RUN || die "계획 점수 학습 실패"
log "계획 점수 학습 종료 → evaluation/${RUN}_plan_scorer/before_after.md"
