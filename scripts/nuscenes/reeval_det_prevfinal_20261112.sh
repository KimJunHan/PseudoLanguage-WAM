#!/bin/bash
# 수정(2026-11-12): 이전 최종(인지 고정 안 함·splat 학습 없음: 2단계 hipad_nusc_laq_v2_teacher_stage2_e3_nuim, MCMC _stage3_sft_mcmc_s0~2)을
#   지금 결정적 평가 규약(HIPAD_DAF_DETERMINISTIC=1 + cudnn_benchmark=False)으로 다시 평가해 절제 실험과 같은 규약으로 비교한다(학습 없음).
#   diag_frozenpercep_splat_20261112.sh 의 복사본, 다른 점은 평가 config 하나: 이전 최종은 splat 잡음 없이 학습했으므로 test_e3_nuim.py
#   (box = 이전 rescore, sel = train(scene_stride 4) 선택 결과 cfg_options 가 rescore_mode 를 직접 정한다).
# 수정(2026-11-12): 사용자 결정 "권장안대로 진행" — nuScenes 이번 최종(인지 고정 + splat MCMC SFT) 계획 L2 0.587 m 가
#   이전 최종 0.500 m·HiP-AD 0.56 m 보다 나쁜 원인 진단(학습 없음, 평가만). 절차·설정은
#   scripts/nuscenes/reeval_detdaf_frozenpercep_splat_20261111.sh 와 같다(결정적 커널 + cudnn_benchmark=False, 같은 test config).
#   다른 점: 체크포인트·출력 이름을 인자로 받고, rescore 를 두 방식 중 하나로 정한다.
#     sel = train(scene_stride 4)에서 splat 설정을 고른 뒤(select_splat_rescore.py dump → select) 그 설정으로 val 평가(최종과 같은 절차)
#     box = splat rescore 끔(rescore_mode=box, 이전 rescore 규칙) — 선택 없이 val 평가
# 사용: setsid nohup bash scripts/nuscenes/diag_frozenpercep_splat_20261112.sh <GPU 0|1> <sel|box> <체크포인트> <출력 이름> \
#         > results/diag_frozenpercep_splat_<이름>_20261112.log 2>&1 < /dev/null &
#   출력 = results/eval_<출력 이름>/ (이미 있으면 정지 — 덮어쓰지 않음)
export MAX_RETRY=${MAX_RETRY:-3}
source /home1/irteam/data-vol1/hipad_env.sh || { echo "hipad_env.sh 실패"; exit 1; }
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
set -e
set -o pipefail
G=${1:?GPU 번호}; MODE=${2:?sel|box}; ck=${3:?체크포인트}; NAME=${4:?출력 이름}
[[ "$G" =~ ^[01]$ ]] || die "GPU 번호 이상: $G (select_splat_rescore dump 는 GPU1 또는 GPU0+HIPAD_ALLOW_GPU0 만 받는다)"
case "$MODE" in sel|box) ;; *) die "방식 이상: $MODE (sel|box)" ;; esac
[[ "$NAME" =~ ^[A-Za-z0-9_.-]+$ ]] || die "출력 이름 이상: $NAME"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$G
[ "$G" = 0 ] && export HIPAD_ALLOW_GPU0=1
export HIPAD_DAF_DETERMINISTIC=1   # 이 스크립트의 자식 프로세스에만
NEED_GB=${NEED_GB:-40}
TEST=configs/nuscenes/v2_teacher/stage2/test_e3_nuim.py  # 수정(2026-11-12): 이전 최종 = splat 잡음 없는 평가 config
BOX="model.head.onedecoder_head.plan_decoder.rescore_mode=box"
EVAL_EXTRA=(cudnn_benchmark=False)
for f in "$TEST" "$ck" tools/select_splat_rescore.py mmdet3d_plugin/ops/daf_det/deformable_aggregation_det_ext.cpython-310-x86_64-linux-gnu.so; do
    [ -f "$f" ] || die "없음: $f"
done
out=results/eval_$NAME
[ -e "$out" ] && die "$out 이 이미 있다 — 덮어쓰지 않음"
$PY - <<'PYEOF' || die "결정적 커널 스위치 확인 실패"
import os, sys
sys.path.insert(0, ".")
import torch
from mmdet3d_plugin.ops import deformable_aggregation as D
assert os.environ.get("HIPAD_DAF_DETERMINISTIC") == "1"
D._daf_det_forward()
assert any("daf_det" in m for m in sys.modules), "daf_det 확장이 import 되지 않았다"
print("[OK] HIPAD_DAF_DETERMINISTIC=1")
PYEOF
log "진단 평가 시작 GPU$G 방식 $MODE 체크포인트 $ck → $out (결정적 커널 + cudnn_benchmark=False)"
check_gpu 0
mkdir -p "$out"
if [ "$MODE" = sel ]; then
    sel=$out/splat_rescore_trainsel
    wait_gpu "$NEED_GB" "가 선택 train 기록 $out"
    $PY tools/select_splat_rescore.py dump "$TEST" "$ck" --out "$sel" --scene_stride 4 --cfg-options "$BOX" \
        2>&1 | tee -a "$out.splat_sel.log" || die "가 선택 기록 실패: $sel"
    CUDA_VISIBLE_DEVICES="" $PY tools/select_splat_rescore.py select "$TEST" --out "$sel" --checkpoint "$ck" \
        2>&1 | tee -a "$out.splat_sel.log" || die "가 선택 실패: $sel"
    read -r -a SELOPT < "$sel/cfg_options.txt"
else
    SELOPT=("$BOX")
fi
log "rescore 설정: ${SELOPT[*]}"
wait_gpu "$NEED_GB" "평가 $out"
run_eval "$TEST" "$ck" "$out" "${SELOPT[@]}" "${EVAL_EXTRA[@]}" || die "평가 실패: $out"
$PY tools/eval_nusc_planning.py "$TEST" "$out/results.pkl" --out "$out/planning_nusc.json" || die "계획 평가 실패: $out"
log "===== 진단 평가 완료 $NAME: $(tr -d '\n ' < "$out/planning_nusc.json" | cut -c1-200)"
