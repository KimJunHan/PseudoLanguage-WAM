#!/bin/bash
# 수정(2026-11-12): B2D 결정적 최종 평가(기동하지 않음; 실행은 사용자 승인 사항) — 새 파일.
#   사용자 결정(11-11, nuScenes·NAVSIM 과 같음): 최종 평가 추론에만 HIPAD_DAF_DETERMINISTIC=1(결정적 deformable aggregation 확장) +
#   --cfg-options cudnn_benchmark=False(tools/test.py 가 config 의 cudnn_benchmark=True 를 적용하면 cuDNN 자동 튜닝으로 실행마다 출력이 다르다).
#   학습에는 넣지 않는다(이 스크립트는 추론만).
#   하는 일: (0) 정적 검사 — test config·체크포인트·결정적 확장 import(CPU) (1) 엄격 적재 검사(tools/navsim/grpo/check_load.py, CPU)
#   (2) GPU 비면 B2D val 개방루프 추론(tools/test.py --eval bbox, scripts/common.sh run_eval) → results.pkl·eval 로그
#   (3) tools/b2d/summarize_openloop_plan.py 로 계획 L2·충돌 요약 JSON(plan_b2d.json)
#   REPEAT=2 이면 같은 체크포인트를 <출력>_repeat 에 한 번 더 추론해 표본별 plan_temp_2hz·지표가 비트 동일한지 확인(다르면 정지).
#   사용: CKPT=<체크포인트> OUT=evaluation/<이름>_det [TEST_CFG=...] [GPU=2] [REPEAT=1|2] [CHAIN_DRYRUN=1] \
#         setsid nohup bash scripts/b2d/final_eval_det_b2d_20261112.sh > results/<로그> 2>&1 < /dev/null &
#   GPU 는 2(B2D 전용) 기본, 0 은 HIPAD_ALLOW_GPU0=1 일 때만(scripts/common.sh check_gpu 규칙). 1·3 은 거부(NAVSIM).
#   CHAIN_DRYRUN=1: 정적 검사·엄격 적재(체크포인트가 있으면)만 하고 끝(폴더 생성·GPU 사용 없음).
source /home1/irteam/data-vol1/hipad_env.sh || { echo "hipad_env.sh source 실패"; exit 1; }
GPU=${GPU:-2}
case "$GPU" in 2) ;; 0) [ "${HIPAD_ALLOW_GPU0:-0}" = 1 ] || { echo "GPU0 은 HIPAD_ALLOW_GPU0=1 일 때만"; exit 1; } ;; *) echo "GPU=$GPU — B2D 는 2(또는 0)"; exit 1 ;; esac
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=$GPU
export OMP_NUM_THREADS=8
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
set -e
unset HIPAD_DAF_DETERMINISTIC   # 추론 명령에만 붙인다
DRY=${CHAIN_DRYRUN:-0}
REPEAT=${REPEAT:-1}
TEST_CFG=${TEST_CFG:-configs/b2d/v2_teacher/stage2/test_e3_nuim.py}
CKPT=${CKPT:-}
OUT=${OUT:-}
OWN_MARK=.b2d_final_eval_det
EVAL_EXTRA=(cudnn_benchmark=False)
case "$DRY" in 0|1) ;; *) die "CHAIN_DRYRUN=$DRY" ;; esac
case "$REPEAT" in 1|2) ;; *) die "REPEAT=$REPEAT (1 또는 2)" ;; esac
[ -n "$CKPT" ] && [ -n "$OUT" ] || die "CKPT·OUT 을 지정할 것"
case "$OUT" in evaluation/*) ;; *) die "OUT=$OUT — evaluation/ 아래만" ;; esac
[ -f "$TEST_CFG" ] || die "없음: $TEST_CFG"
check_gpu 0

gpu_idle() {
    local a
    a=$(nvidia-smi -i "$1" --query-compute-apps=pid --format=csv,noheader) || die "nvidia-smi 실패(GPU$1)"
    [ -z "$a" ] && return 0
    log "  GPU$1 사용 중(PID $(echo $a | tr '\n' ' '))"; return 1
}

claim_dir() {
    local d=$1
    if [ -e "$d" ] && [ ! -f "$d/$OWN_MARK" ]; then die "$d 가 이미 있고 이 스크립트가 만든 폴더가 아니다(표식 $OWN_MARK 없음) — 덮어쓰지 않음"; fi
    [ "$DRY" = 1 ] && return 0
    mkdir -p "$d"; [ -f "$d/$OWN_MARK" ] || echo "$(date) $0 pid $$ ckpt $CKPT" > "$d/$OWN_MARK"
}

infer_det() {  # $1 출력 폴더
    local out=$1
    claim_dir "$out"
    [ "$DRY" = 1 ] && { log "[DRYRUN] 추론 생략: $out"; return 0; }
    if [ -f "$out/.infer_done" ]; then log "$out 추론 이미 완료 — 넘어감"; return 0; fi
    until gpu_idle "$GPU"; do log "GPU$GPU 사용 중 — 10분 뒤 재확인"; sleep 600; done
    HIPAD_DAF_DETERMINISTIC=1 run_eval "$TEST_CFG" "$CKPT" "$out" "${EVAL_EXTRA[@]}" || die "$out 추론 실패"
    [ -f "$out/results.pkl" ] || die "$out/results.pkl 이 없다"
    touch "$out/.infer_done"
}

log "=== B2D 결정적 최종 평가 (GPU$GPU, ckpt $CKPT, cfg $TEST_CFG, out $OUT, REPEAT=$REPEAT, DRYRUN=$DRY) ==="
HIPAD_DAF_DETERMINISTIC=1 CUDA_VISIBLE_DEVICES="" PYTHONPATH=. $PY - <<'PYEOF' > /dev/null 2>&1 || die "결정적 커널 스위치 확인 실패(mmdet3d_plugin/ops/daf_det)"
import os, sys
from mmdet3d_plugin.ops import deformable_aggregation as D
assert os.environ.get("HIPAD_DAF_DETERMINISTIC") == "1"
D._daf_det_forward()
assert any("daf_det" in m for m in sys.modules)
PYEOF
log "결정적 커널 확장 import 확인, 추론 추가 옵션: HIPAD_DAF_DETERMINISTIC=1 --cfg-options ${EVAL_EXTRA[*]}"
for d in "$OUT" "${OUT}_repeat"; do
    if [ -e "$d" ] && [ ! -f "$d/$OWN_MARK" ]; then die "$d 가 이미 있고 이 스크립트가 만든 폴더가 아니다 — 덮어쓰지 않음"; fi
done
if [ -f "$CKPT" ]; then
    CUDA_VISIBLE_DEVICES="" PYTHONPATH=. $PY tools/navsim/grpo/check_load.py --config "$TEST_CFG" --ckpt "$CKPT" || die "엄격 적재 실패: $TEST_CFG ← $CKPT"
else
    [ "$DRY" = 1 ] && log "[DRYRUN] 체크포인트 아직 없음: $CKPT (실제 실행이면 정지)" || die "체크포인트 없음: $CKPT"
fi
[ "$DRY" = 1 ] && { log "=== DRYRUN 끝(폴더 생성·GPU 사용 없음) ==="; exit 0; }

infer_det "$OUT"
PYTHONPATH=. $PY tools/b2d/summarize_openloop_plan.py "$OUT/results.pkl" --out "$OUT/plan_b2d.json" || die "요약 실패"
if [ "$REPEAT" = 2 ]; then
    infer_det "${OUT}_repeat"
    PYTHONPATH=. $PY tools/b2d/summarize_openloop_plan.py "${OUT}_repeat/results.pkl" --out "${OUT}_repeat/plan_b2d.json" \
        --compare "$OUT/results.pkl" || die "결정성 검사 실패: 두 번 추론한 출력이 비트 동일하지 않다(${OUT}_repeat/plan_b2d.json)"
fi
log "=== 완료: $OUT/plan_b2d.json ==="
