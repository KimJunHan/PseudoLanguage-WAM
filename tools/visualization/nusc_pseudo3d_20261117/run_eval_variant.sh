#!/bin/bash
# 수정(2026-11-17): 새 파일 — 모델 3D 추정 시각화(nusc_pseudo3d_20261117)용 평가 1회 실행기.
#   최종 nuScenes LaQ-AD(MCMC SFT 시드 0 EMA)와 같은 평가 규약(scripts/nuscenes/reeval_det_prevfinal_20261112.sh):
#   test config v2_teacher/stage2/test_e3_nuim.py + train 선택 splat rescore cfg_options + cudnn_benchmark=False
#   + HIPAD_DAF_DETERMINISTIC=1. 추가 cfg-options(예: 언어 게이트 ×0)를 뒤에 붙인다.
#   추적·motion 평가는 끈다(검출·지도만), 계획 L2 는 eval_nusc_planning.py 로 따로 산출.
# 사용: bash run_eval_variant.sh <출력 이름> <체크포인트> [추가 cfg-options ...]
#   출력 = results/pseudo3d_20261117/<출력 이름>/ (있으면 정지). GPU3 고정.
source /home1/irteam/data-vol1/hipad_env.sh || exit 1
set -e; set -o pipefail
NAME=${1:?출력 이름}; CK=${2:?체크포인트}; shift 2
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=3
export HIPAD_DAF_DETERMINISTIC=1
export PYTHONPATH=.
PY=/home1/irteam/data-vol1/anaconda3/envs/hipad_bw/bin/python
TEST=${TEST:-configs/nuscenes/v2_teacher/stage2/test_e3_nuim.py}
SEL=results/eval_prevfinal_m0_ema_det_sel/splat_rescore_trainsel/cfg_options.txt
read -r -a SELOPT < "$SEL"
OUT=results/pseudo3d_20261117/$NAME
[ -e "$OUT" ] && { echo "$OUT 이미 있음 — 정지"; exit 1; }
mkdir -p "$OUT"
$PY - <<'PYEOF'
import os, sys
sys.path.insert(0, ".")
from mmdet3d_plugin.ops import deformable_aggregation as D
assert os.environ.get("HIPAD_DAF_DETERMINISTIC") == "1"
D._daf_det_forward()
assert any("daf_det" in m for m in sys.modules)
print("[OK] HIPAD_DAF_DETERMINISTIC=1")
PYEOF
echo "[$(date)] EVAL $TEST $CK -> $OUT opts: ${SELOPT[*]} $*"
$PY tools/test.py "$TEST" "$CK" --eval bbox --out "$OUT/results.pkl" \
    --cfg-options evaluation.jsonfile_prefix="$OUT" evaluation.eval_mode.with_tracking=False \
    evaluation.eval_mode.with_motion=False cudnn_benchmark=False "${SELOPT[@]}" "$@" 2>&1 | tee "$OUT/eval.log"
$PY tools/eval_nusc_planning.py "$TEST" "$OUT/results.pkl" --out "$OUT/planning_nusc.json"
echo "[$(date)] DONE $NAME"
