#!/bin/bash
# 수정(2026-11-09): N-A16 — NAVSIM navtest 학생 프레임당 추론 시간 일괄 측정(GPU0, 배치 1). 새 파일.
#   사용자 결정(11-09): 연산시간은 NAVSIM test 에서만. 측정 도구 = tools/latency/navsim_latency_20261109.py.
#   설정마다 flock /tmp/claude-500/gpu0_timing.lock 을 잡고(직렬화), 측정 전·중·후 GPU0 클럭·사용률·다른 프로세스·CPU loadavg 를 json 에 남긴다.
#   REQUIRE_IDLE=1(본 측정 기본)이면 GPU0 에 다른 프로세스가 있을 때 그 설정을 시작하지 않고 멈춘다(N-C7: 측정 창 동안 다른 작업 정리 필요).
#   행(이름|variant|precision|quant|scope):
#     eager_mixed      원본 eager, config 정밀도(백본 fp16·FPN bf16)               — 기준
#     graph_mixed      CUDA Graph(student_bench_navsim.make_navsim_fast)              — 최적 경로
#     eager_fp32       원본 eager fp32
#     eager_int8_bb    navtrain 보정 + 가짜 양자화 백본+FPN INT8 — **배포 INT8 지연이 아님**(연산 원 정밀도, hook 비용 포함; 표시만)
#   교사 주기: TEACHER_JSONS(이름=경로 목록, 기본 = 11-05 NAVSIM 교사 측정 2 종) 와 PERIODS(기본 1,2,4,8)로 프레임당 평균 ≈ 교사/P + 학생 표를 붙인다.
#   사용:
#     source /home1/irteam/data-vol1/hipad_env.sh
#     CFG=configs/navsim/v2_teacher/stage2/test_e3_nuim.py CKPT=<S2 EMA> TAG=<이름> [ONLY=eager_mixed,graph_mixed] [N=300 WARMUP=30] \
#       setsid nohup bash scripts/navsim/run_latency_navsim_20261109.sh > results/navsim_ptq_latency_20261109/latency_<TAG>.log 2>&1 < /dev/null &
source /home1/irteam/data-vol1/hipad_env.sh || { echo "hipad_env.sh 실패"; exit 1; }
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
set -o pipefail
export CUDA_VISIBLE_DEVICES=0 HIPAD_ALLOW_GPU0=1
check_gpu 0
CFG=${CFG:?CFG}; CKPT=${CKPT:?CKPT}; TAG=${TAG:?TAG}
ONLY=${ONLY:-}; N=${N:-300}; WARMUP=${WARMUP:-30}; LIMIT_SCENES=${LIMIT_SCENES:-0}; REQUIRE_IDLE=${REQUIRE_IDLE:-1}
PERIODS=${PERIODS:-1,2,4,8}; MAX_GPU_GB=${MAX_GPU_GB:-20}
TEACHER_JSONS=${TEACHER_JSONS:-"ctx_graph_reuse=docs/latency/navsim/teacher_latency_nav_ctx_graph_reuse.json n2_lm_last=docs/latency/navsim/teacher_latency_nav_n2_lm_last.json"}
LOCK=/tmp/claude-500/gpu0_timing.lock
OUT=results/navsim_ptq_latency_20261109/latency/$TAG; mkdir -p "$OUT"
[ -f "$CFG" ] && [ -f "$CKPT" ] || die "config/체크포인트 없음"
B=/home1/irteam/data-vol1/anaconda3/envs/hipad_bw/bin
export CC=$B/x86_64-conda-linux-gnu-cc CXX=$B/x86_64-conda-linux-gnu-g++ PYTHONPATH=.   # run_navsim_idle_20261105.sh 와 같음(graph 빌드)
ROWS=("eager_mixed|eager|mixed|none|bb" "graph_mixed|graph_post_cw|mixed|none|bb" "eager_fp32|eager|fp32|none|bb" "eager_int8_bb|eager|mixed|int8|bb")
sel() { [ -z "$ONLY" ] || [[ ",$ONLY," == *",$1,"* ]]; }
idle_arg=(); [ "$REQUIRE_IDLE" = 1 ] && idle_arg=(--require-idle)
fail=0
for r in "${ROWS[@]}"; do
  IFS='|' read -r name var prec q sc <<< "$r"; sel "$name" || continue
  [ -e "$OUT/$name.json" ] && die "$OUT/$name.json 이 이미 있다"
  exec 9>"$LOCK"; log "GPU0 잠금 대기($name)"; flock 9; log "GPU0 잠금 획득($name)"
  $PY tools/latency/navsim_latency_20261109.py "$CFG" "$CKPT" --out "$OUT/$name.json" --variant "$var" --precision "$prec" \
      --quant "$q" --scope "$sc" --warmup "$WARMUP" --n "$N" --limit-scenes "$LIMIT_SCENES" --periods "$PERIODS" \
      --max-gpu-gb "$MAX_GPU_GB" --teacher-json $TEACHER_JSONS "${idle_arg[@]}" > "$OUT/$name.log" 2>&1
  rc=$?
  exec 9>&-; log "GPU0 잠금 해제($name) rc=$rc"
  grep -E "^\[latency\]|^  교사|중단|Error|error" "$OUT/$name.log" | tail -12
  [ $rc = 0 ] || { log "[실패] $name — $OUT/$name.log"; fail=1; }
done
[ $fail = 0 ] || die "실패한 설정이 있다"
log "=== 완료 → $OUT"
