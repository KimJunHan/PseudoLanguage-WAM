#!/bin/bash
# 수정(2026-11-11): 사용자 결정 "평가 전용 결정적 커널" — nuScenes 인지 고정 + splat MCMC SFT 시드별 EMA 체크포인트를
#   결정적 deformable_aggregation 순전파(HIPAD_DAF_DETERMINISTIC=1, mmdet3d_plugin/ops/daf_det, docs/daf_deterministic_forward_20261111.diff)로
#   다시 평가한다. 절차는 chain_frozen_percep_splat_g0_20261110.sh 의 full_eval 과 같다(가 선택 train 기록 → CPU 선택 → val 평가 → 계획 채점);
#   다른 점은 (1) 결정적 커널 스위치, (2) 출력 폴더 접미사 _detdaf(원 체인 결과는 그대로 둠), (3) GPU·시드를 인자로 받음, (4) 선택적 대기 조건.
#   학습 없음. 원 체인과 같은 체크포인트·config·선택 규칙.
# 사용: setsid nohup bash scripts/nuscenes/reeval_detdaf_frozenpercep_splat_20261111.sh <GPU> "<시드들>" [대기 로그 파일] [대기 정규식] \
#         > results/reeval_detdaf_splat_g<GPU>_20261111.log 2>&1 < /dev/null &
#   대기 로그·정규식이 있으면 그 파일에 정규식 줄이 생길 때까지 5분 간격으로 기다린 뒤 시작한다(예: GPU1 = B2D fold A 종료 줄).
export MAX_RETRY=${MAX_RETRY:-3}
source /home1/irteam/data-vol1/hipad_env.sh || { echo "hipad_env.sh 실패"; exit 1; }
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
set -e
set -o pipefail
G=${1:?GPU 번호}; SEEDS=${2:?시드}; WAIT_FILE=${3:-}; WAIT_RE=${4:-}
[[ "$G" =~ ^[01]$ ]] || die "GPU 번호 이상: $G (select_splat_rescore dump 는 GPU1 또는 GPU0+HIPAD_ALLOW_GPU0 만 받는다 — 검토 B)"
{ [ -n "$WAIT_FILE" ] && [ -z "$WAIT_RE" ]; } && die "대기 파일과 정규식은 함께 줘야 한다(검토 B)"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$G
[ "$G" = 0 ] && export HIPAD_ALLOW_GPU0=1
export HIPAD_DAF_DETERMINISTIC=1   # 이 스크립트의 자식 프로세스에만(학습 체인 환경에는 없음)
NEED_GB=${NEED_GB:-40}
C=configs/nuscenes/v2_teacher/stage2
TEST=$C/test_e3_nuim_splat.py
BOX="model.head.onedecoder_head.plan_decoder.rescore_mode=box"
MAXS=7032
# 수정(2026-11-12): 결정적 커널만으로는 부족 — tools/test.py 가 config 의 cudnn_benchmark=True 를 적용해 cuDNN 자동 튜닝이 실행마다
#   다른 합성곱 알고리즘을 고른다(실측: 같은 입력 40 표본, 결정적 커널 + benchmark 켬 → 전부 다름 최대 1.6e-3; benchmark 끔 → GPU0·GPU1·
#   프로세스 간 비트 동일). 평가에 cudnn_benchmark=False 를 넘긴다. 선택 기록(dump)은 benchmark 를 켜지 않으므로 그대로 유효.
#   SUFFIX(기본 _detdaf) = 출력 폴더 접미사, SEL_FROM_SUFFIX 가 있으면 그 폴더의 선택(splat_rescore_trainsel)을 복사해 재사용(같은 체크포인트일 때만).
SUFFIX=${SUFFIX:-_detdaf}
SEL_FROM_SUFFIX=${SEL_FROM_SUFFIX:-}
EVAL_EXTRA=(cudnn_benchmark=False)
for f in "$TEST" tools/select_splat_rescore.py mmdet3d_plugin/ops/daf_det/deformable_aggregation_det_ext.cpython-310-x86_64-linux-gnu.so; do
    [ -f "$f" ] || die "없음: $f"
done
# 결정적 커널이 실제로 쓰이는지(스위치 → 새 확장 import) 시작 전에 확인
$PY - <<'PYEOF' || die "결정적 커널 스위치 확인 실패"
import os, sys
sys.path.insert(0, ".")
import torch
from mmdet3d_plugin.ops import deformable_aggregation as D
assert os.environ.get("HIPAD_DAF_DETERMINISTIC") == "1"
f = D._daf_det_forward()   # 새 확장을 실제로 import(실패하면 여기서 멈춤)
assert "daf_det" in getattr(f, "__module__", "") or any("daf_det" in m for m in sys.modules), "daf_det 확장이 import 되지 않았다"
print("[OK] HIPAD_DAF_DETERMINISTIC=1, 결정적 확장:", [m for m in sys.modules if "daf_det" in m])
PYEOF
log "재평가 시작 GPU$G 시드 [$SEEDS] (결정적 커널)"
if [ -n "$WAIT_FILE" ]; then
    until grep -qE "$WAIT_RE" "$WAIT_FILE" 2>/dev/null; do log "대기: $WAIT_FILE 에 /$WAIT_RE/ 줄 없음 → 5분 뒤"; sleep 300; done
    log "대기 조건 충족: $(grep -E "$WAIT_RE" "$WAIT_FILE" | tail -1)"
fi
check_gpu 0
for seed in $SEEDS; do
    name=hipad_nusc_laq_v2_teacher_stage3_sft_mcmc_frozenpercep_splat_s$seed
    ck=results/$name/iter_${MAXS}_ema.pth
    out=results/eval_${name}_ema${SUFFIX}
    if [ -n "$SEL_FROM_SUFFIX" ] && [ ! -e "$out/splat_rescore_trainsel" ]; then
        src=results/eval_${name}_ema${SEL_FROM_SUFFIX}/splat_rescore_trainsel
        [ "$(cat "$src/checkpoint.txt" 2>/dev/null)" = "$(realpath "$ck")" ] && [ -f "$src/cfg_options.txt" ] || die "재사용할 선택 없음/체크포인트 불일치: $src"
        mkdir -p "$out"; cp -a "$src" "$out/" || die "선택 복사 실패"; log "선택 재사용(복사): $src → $out/"
    fi
    [ -f "$ck" ] || die "체크포인트 없음: $ck"
    log "=== 시드 $seed → $out ==="
    if [ -f "$out/planning_nusc.json" ]; then log "이미 완료: $out"; continue; fi
    sel=$out/splat_rescore_trainsel
    if [ -f "$sel/cfg_options.txt" ] && [ "$(cat "$sel/checkpoint.txt" 2>/dev/null)" = "$(realpath "$ck")" ]; then
        log "가 선택 이미 완료(같은 체크포인트): $sel"
    else
        [ -f "$sel/cfg_options.txt" ] && die "$sel 의 선택은 다른 체크포인트 것"
        wait_gpu "$NEED_GB" "가 선택 train 기록 $out"
        $PY tools/select_splat_rescore.py dump "$TEST" "$ck" --out "$sel" --scene_stride 4 --cfg-options "$BOX" \
            2>&1 | tee -a "$out.splat_sel.log" || die "가 선택 기록 실패: $sel"
        CUDA_VISIBLE_DEVICES="" $PY tools/select_splat_rescore.py select "$TEST" --out "$sel" --checkpoint "$ck" \
            2>&1 | tee -a "$out.splat_sel.log" || die "가 선택 실패: $sel"
    fi
    read -r -a SELOPT < "$sel/cfg_options.txt"
    log "가 선택(train): ${SELOPT[*]}"
    wait_gpu "$NEED_GB" "평가 $out"
    run_eval "$TEST" "$ck" "$out" "${SELOPT[@]}" "${EVAL_EXTRA[@]}" || die "평가 실패: $out"
    $PY tools/eval_nusc_planning.py "$TEST" "$out/results.pkl" --out "$out/planning_nusc.json" || die "계획 평가 실패: $out"
    log "시드 $seed 완료: $(tr -d '\n ' < "$out/planning_nusc.json" | cut -c1-200)"
done
log "===== 재평가 완료 GPU$G 시드 [$SEEDS]"
