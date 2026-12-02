#!/bin/bash
# 새 파일(2026-11-18): 사용자 승인 작업 — nuScenes "MCMC 후보 SFT vs GT 궤적 SFT vs 무작위 후보 SFT" 비교를
#   결정적 평가 규약(HIPAD_DAF_DETERMINISTIC=1 + cudnn_benchmark=False)으로 다시 평가한다(학습 없음, 평가만).
#   절차는 reeval_det_prevfinal_20261112.sh(이전 최종 = MCMC SFT 3 시드의 결정적 재평가)와 같다:
#     test config test_e3_nuim.py(splat 잡음 없이 학습한 모델용), EMA 체크포인트 iter_7032_ema.pth.
#   rescore 두 방식:
#     box  = rescore_mode=box
#     splat = 최종 모델이 train(scene_stride 4)으로 고른 설정을 그대로 재사용(val 조정 없음, 새 선택 없음):
#             rescore_mode=splat splat_sigma_v=0.0 splat_penalty=1.0 (results/eval_prevfinal_m{0,2}_ema_det_sel/splat_rescore_trainsel/cfg_options.txt)
#   CPU 제한: OMP/MKL 4, data.workers_per_gpu=6 (데이터 적재 일꾼 수만 바뀌고 표본 순서·출력은 같다).
#   출력 = 새 폴더 results/eval_<이름>_detdaf_nb[_box] 만 만든다(이미 planning_nusc.json 이 있으면 건너뜀 = 재개, 폴더만 있으면 정지).
# 사용: setsid nohup bash scripts/nuscenes/reeval_det_sft_target_ablation_20261118.sh <GPU 0|1> <작업>... \
#         > results/reeval_det_sft_target_ablation_g<GPU>_20261118.log 2>&1 < /dev/null &
#   작업 = <방법 gt|randc|mcmc>:<시드>:<box|splat>  예) gt:0:box randc:2:splat
export MAX_RETRY=${MAX_RETRY:-3}
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
source /home1/irteam/data-vol1/hipad_env.sh || { echo "hipad_env.sh 실패"; exit 1; }
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
set -e
set -o pipefail
G=${1:?GPU 번호}; shift
[ $# -gt 0 ] || die "작업 없음"
[[ "$G" =~ ^[01]$ ]] || die "GPU 번호 이상: $G (nuScenes 평가는 GPU1 또는 공용 GPU0)"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$G
[ "$G" = 0 ] && export HIPAD_ALLOW_GPU0=1
export HIPAD_DAF_DETERMINISTIC=1   # 이 스크립트의 자식 프로세스에만
NEED_GB=${NEED_GB:-40}
TEST=configs/nuscenes/v2_teacher/stage2/test_e3_nuim.py
P=model.head.onedecoder_head.plan_decoder
BOX=("$P.rescore_mode=box")
SPLAT=("$P.rescore_mode=splat" "$P.splat_sigma_v=0.0" "$P.splat_penalty=1.0")
EVAL_EXTRA=(cudnn_benchmark=False data.workers_per_gpu=6)
for f in "$TEST" tools/eval_nusc_planning.py mmdet3d_plugin/ops/daf_det/deformable_aggregation_det_ext.cpython-310-x86_64-linux-gnu.so; do
    [ -f "$f" ] || die "없음: $f"
done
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
check_gpu 0
log "재평가 시작 GPU$G 작업 [$*] (결정적 커널 + cudnn_benchmark=False, test=$TEST, OMP=$OMP_NUM_THREADS)"
for job in "$@"; do
    IFS=: read -r meth seed mode <<< "$job"
    [[ "$meth" =~ ^(gt|randc|mcmc)$ && "$seed" =~ ^[0-9]$ && "$mode" =~ ^(box|splat)$ ]] || die "작업 이상: $job"
    name=hipad_nusc_laq_v2_teacher_stage3_sft_${meth}_s${seed}
    ck=results/$name/iter_7032_ema.pth
    [ -f "$ck" ] || die "체크포인트 없음: $ck"
    if [ "$mode" = box ]; then out=results/eval_${name}_ema_detdaf_nb_box; OPTS=("${BOX[@]}")
    else out=results/eval_${name}_ema_detdaf_nb; OPTS=("${SPLAT[@]}"); fi
    if [ -f "$out/planning_nusc.json" ]; then log "이미 완료: $out"; continue; fi
    [ -e "$out" ] && die "$out 이 이미 있다(미완료) — 덮어쓰지 않음, 확인 후 수동 정리"
    log "=== $job: $ck → $out (${OPTS[*]})"
    wait_gpu "$NEED_GB" "평가 $out"
    run_eval "$TEST" "$ck" "$out" "${OPTS[@]}" "${EVAL_EXTRA[@]}" || die "평가 실패: $out"
    $PY tools/eval_nusc_planning.py "$TEST" "$out/results.pkl" --out "$out/planning_nusc.json" || die "계획 평가 실패: $out"
    log "$job 완료: $(tr -d '\n ' < "$out/planning_nusc.json" | cut -c1-200)"
done
log "===== 재평가 완료 GPU$G 작업 [$*]"
