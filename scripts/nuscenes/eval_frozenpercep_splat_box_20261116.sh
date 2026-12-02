#!/bin/bash
# 수정(2026-11-16): 사용자 결정(11-16 "3번은 진행하자") — nuScenes 2×2 절제의 빈 칸 "인지 고정 + splat 학습" 을 box rescore 로 평가한다.
#   같은 칸의 train 선택 splat rescore 값(0.587, results/eval_<name>_ema_detdaf_nb)은 reeval_detdaf_frozenpercep_splat_20261111.sh
#   (SUFFIX=_detdaf_nb) 로 만들었다. 이 스크립트는 그와 같은 체크포인트·test config(test_e3_nuim_splat.py)·결정적 규약
#   (HIPAD_DAF_DETERMINISTIC=1 + cudnn_benchmark=False)으로 rescore 만 box 로 바꿔 평가한다 — 다른 세 칸의 box 평가
#   (ablate_*_g0_20261112.sh 의 eval_box: run_eval TEST ckpt out "$BOX" cudnn_benchmark=False)와 같은 방식. 학습 없음.
#   출력 results/eval_<name>_ema_detdaf_nb_box (새 폴더만 만든다; 이미 planning_nusc.json 이 있으면 그 시드는 건너뜀 = 재개).
# 사용: setsid nohup bash scripts/nuscenes/eval_frozenpercep_splat_box_20261116.sh 0 "0 1 2" \
#         > results/eval_frozenpercep_splat_box_g0_20261116.log 2>&1 < /dev/null &
export MAX_RETRY=${MAX_RETRY:-3}
source /home1/irteam/data-vol1/hipad_env.sh || { echo "hipad_env.sh 실패"; exit 1; }
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
set -e
set -o pipefail
G=${1:?GPU 번호}; SEEDS=${2:?시드}
[[ "$G" =~ ^[01]$ ]] || die "GPU 번호 이상: $G (nuScenes 평가는 GPU1 또는 공용 GPU0)"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$G
[ "$G" = 0 ] && export HIPAD_ALLOW_GPU0=1
export HIPAD_DAF_DETERMINISTIC=1   # 이 스크립트의 자식 프로세스에만
NEED_GB=${NEED_GB:-40}
C=configs/nuscenes/v2_teacher/stage2
TEST=$C/test_e3_nuim_splat.py
BOX="model.head.onedecoder_head.plan_decoder.rescore_mode=box"
MAXS=7032
EVAL_EXTRA=(cudnn_benchmark=False)
for f in "$TEST" tools/eval_nusc_planning.py mmdet3d_plugin/ops/daf_det/deformable_aggregation_det_ext.cpython-310-x86_64-linux-gnu.so; do
    [ -f "$f" ] || die "없음: $f"
done
$PY - <<'PYEOF' || die "결정적 커널 스위치 확인 실패"
import os, sys
sys.path.insert(0, ".")
import torch
from mmdet3d_plugin.ops import deformable_aggregation as D
assert os.environ.get("HIPAD_DAF_DETERMINISTIC") == "1"
f = D._daf_det_forward()
assert "daf_det" in getattr(f, "__module__", "") or any("daf_det" in m for m in sys.modules), "daf_det 확장이 import 되지 않았다"
print("[OK] HIPAD_DAF_DETERMINISTIC=1, 결정적 확장:", [m for m in sys.modules if "daf_det" in m])
PYEOF
log "box 평가 시작 GPU$G 시드 [$SEEDS] (결정적 커널, test=$TEST)"
check_gpu 0
for seed in $SEEDS; do
    name=hipad_nusc_laq_v2_teacher_stage3_sft_mcmc_frozenpercep_splat_s$seed
    ck=results/$name/iter_${MAXS}_ema.pth
    out=results/eval_${name}_ema_detdaf_nb_box
    [ -f "$ck" ] || die "체크포인트 없음: $ck"
    log "=== 시드 $seed → $out ==="
    if [ -f "$out/planning_nusc.json" ]; then log "이미 완료: $out"; continue; fi
    wait_gpu "$NEED_GB" "평가(box) $out"
    run_eval "$TEST" "$ck" "$out" "$BOX" "${EVAL_EXTRA[@]}" || die "평가 실패: $out"
    $PY tools/eval_nusc_planning.py "$TEST" "$out/results.pkl" --out "$out/planning_nusc.json" || die "계획 평가 실패: $out"
    log "시드 $seed 완료: $(tr -d '\n ' < "$out/planning_nusc.json" | cut -c1-200)"
done
# 같은 칸의 box / train 선택 splat 3 시드 평균(요약; 둘 다 있을 때만)
$PY - $SEEDS <<'PYEOF' | tee results/ablate_frozen_splat_box_20261116_summary.txt
import json, os, sys, statistics as st
seeds = sys.argv[1:]
base = "results/eval_hipad_nusc_laq_v2_teacher_stage3_sft_mcmc_frozenpercep_splat_s{}_ema_detdaf_nb{}"
print("인지 고정 + splat 학습, MCMC SFT EMA, 결정적 커널 + cudnn_benchmark=False, 시드", " ".join(seeds))
for mode, suf in (("box", "_box"), ("splatsel(train 선택)", "")):
    ps = [base.format(s, suf) + "/planning_nusc.json" for s in seeds]
    if not all(os.path.isfile(p) for p in ps):
        print(f"## {mode}: 일부 없음"); continue
    js = [json.load(open(p)) for p in ps]
    l2 = [j["L2"]["avg"] for j in js]; col = [j["obj_box_col"]["avg"] for j in js]
    print(f"## {mode}: L2 avg 평균 {st.mean(l2):.4f} 표준편차 {st.pstdev(l2):.4f} 시드별 {[round(x, 4) for x in l2]}"
          f" / obj_box_col avg 평균 {st.mean(col):.4f}")
PYEOF
log "===== box 평가 완료 GPU$G 시드 [$SEEDS]"
