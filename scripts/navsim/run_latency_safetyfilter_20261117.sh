#!/bin/bash
# 수정(2026-11-17): NAVSIM 최종 모델(안전 보상 GRPO full_s0) 지연 — 필터 없음 vs 안전 판정 필터(규칙 A τ 0.2 δ 0.1, s0 헤드) 같은 세션. 신규 파일.
#   필터 없음 행 = 기존 scripts/navsim/run_latency_navsim_20261109.sh 그대로(ONLY=eager_mixed,graph_mixed,eager_fp32).
#   필터 행     = tools/latency/navsim_latency_safetyfilter_20261117.py(같은 규약 + 필터, 결정 검사·필터 단독 측정).
#   순서: 필터 없음 3 행 → 필터 3 행 → 반복 쌍(graph_mixed 필터 없음·필터) — 같은 세션 안 흔들림 확인용.
#   GPU0 만. GPU0 에 연산 프로세스가 없을 때까지 기다린 뒤 시작(각 행은 --require-idle). 행마다 GPU0 잠금.
#   끝나면(성공·실패 모두) results/navsim_ptq_latency_20261109/latency/.safetyfilter_latency_done 생성.
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
BASE=results/navsim_ptq_latency_20261109/latency
DONE=$BASE/.safetyfilter_latency_done
trap 'echo "$(date "+%F %T") rc=$rc" > $DONE' EXIT
rc=1
source /home1/irteam/data-vol1/hipad_env.sh || exit 1
export CUDA_VISIBLE_DEVICES=0 HIPAD_ALLOW_GPU0=1 PYTHONPATH=.
B=/home1/irteam/data-vol1/anaconda3/envs/hipad_bw/bin
export CC=$B/x86_64-conda-linux-gnu-cc CXX=$B/x86_64-conda-linux-gnu-g++
CFG=configs/navsim/v2_teacher/stage2/test_e3_nuim_gtfilt_vz0_b32.py
CKPT=results/grpo_navsim_safe_20261116/runs/full_s0/final_ema.pth
HEADS=results/navsim_safety_scorer_safe_20261117/heads_x/heads.pt
RULE=results/navsim_safety_scorer_safe_20261117/rule_chosen.json
TAG=safe_full_s0_safetyfilter_20261117
OUT=$BASE/$TAG
TJ="ctx_graph_reuse=docs/latency/navsim/teacher_latency_nav_ctx_graph_reuse.json n2_lm_last=docs/latency/navsim/teacher_latency_nav_n2_lm_last.json"
LOCK=/tmp/claude-500/gpu0_timing.lock
log() { echo "$(date '+%F %T') $*"; }
while [ -n "$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader)" ]; do log "GPU0 사용 중 — 대기"; sleep 60; done
fail=0
nofilter() {   # $1 = 하위 TAG, $2 = ONLY
  CFG=$CFG CKPT=$CKPT TAG=$TAG/$1 ONLY=$2 REQUIRE_IDLE=1 bash scripts/navsim/run_latency_navsim_20261109.sh || { log "[실패] 필터 없음 $1 $2"; fail=1; }
}
filtered() {   # $1 = 하위 폴더, $2 = 행 이름, $3 = variant, $4 = precision
  mkdir -p $OUT/$1
  exec 9>"$LOCK"; log "GPU0 잠금 대기(필터 $2)"; flock 9; log "GPU0 잠금 획득(필터 $2)"
  python tools/latency/navsim_latency_safetyfilter_20261117.py $CFG $CKPT --out $OUT/$1/$2.json --variant $3 --precision $4 \
    --heads $HEADS --rule-json $RULE --teacher-json $TJ --require-idle > $OUT/$1/$2.log 2>&1
  local r=$?; exec 9>&-; log "GPU0 잠금 해제(필터 $2) rc=$r"
  grep -E "^\[latency|^  교사|실패|중단|Error" $OUT/$1/$2.log | tail -8
  [ $r = 0 ] || { log "[실패] 필터 $2"; fail=1; }
}
nofilter nofilter eager_mixed,graph_mixed,eager_fp32
filtered filter eager_mixed eager mixed
filtered filter graph_mixed graph_post_cw mixed
filtered filter eager_fp32 eager fp32
nofilter nofilter_rep2 graph_mixed
filtered filter_rep2 graph_mixed graph_post_cw mixed
[ $fail = 0 ] && rc=0
log "=== 끝 fail=$fail → $OUT"
