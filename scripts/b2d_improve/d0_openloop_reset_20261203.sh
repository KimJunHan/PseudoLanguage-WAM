#!/bin/bash
# 수정(2026-12-03): 새 파일 — D0 진단(docs/b2d_improve_prereg_20261203.md §5): 우리 B2D 학생 4 단계(2 단계 EMA, MCMC SFT s0 EMA, GRPO full_s0 EMA,
#   GRPO 횡 항 v2 EMA)를 B2D val 개방 루프로 같은 규약(장면 경계 뱅크 초기화 reset_bank_on_scene_change=True, 결정적 DAF, cudnn_benchmark=False)에서
#   다시 잰다. 공식 HiP-AD 가중치는 쓰지 않는다(사용자 12-03). GPU3(사용자 승인: GPU 0/2/3 가벼운 진단), 순차, 각 ≈ 30 분.
source /home1/irteam/data-vol1/hipad_env.sh || exit 1
R=/home1/irteam/data-vol1/src/HiP-AD_refactor; cd $R || exit 1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU:-3} OMP_NUM_THREADS=8 PYTHONPATH=$R:$PYTHONPATH
PY=/home1/irteam/data-vol1/anaconda3/envs/hipad_bw/bin/python
CFG=configs/b2d/v2_teacher/stage2/test_e3_nuim.py
declare -A CK=( [stage2]=results/hipad_b2d_laq_v2_teacher_stage2_e3_nuim/iter_176064_ema.pth
                [sft]=results/hipad_b2d_laq_v2_teacher_stage3_sft_mcmc_s0/iter_35212_ema.pth
                [grpo]=results/b2d_grpo_20261112/runs/full_s0/final_ema.pth
                [grpolat2]=results/b2d_grpo_lateral_v2_20261125/runs/full_s0/final_ema.pth )
for n in ${ORDER:-grpo stage2 sft grpolat2}; do
    out=evaluation/b2d_d0_${n}_reset_20261203
    [ -f $out/.infer_done ] && { echo "$out 완료 — 넘어감"; continue; }
    mkdir -p $out
    echo "[$(date '+%F %T')] D0 $n ckpt ${CK[$n]} → $out"
    HIPAD_DAF_DETERMINISTIC=1 $PY tools/test.py $CFG ${CK[$n]} --eval bbox --out $out/results.pkl \
        --cfg-options evaluation.jsonfile_prefix=$out cudnn_benchmark=False model.reset_bank_on_scene_change=True \
        > $out/eval_$(date +%m%d_%H%M).log 2>&1
    rc=$?
    echo "[$(date '+%F %T')] D0 $n rc=$rc"
    [ $rc = 0 ] && [ -f $out/results.pkl ] && touch $out/.infer_done || { echo "[중단] $n 실패 rc=$rc"; exit $rc; }
done
echo "[$(date '+%F %T')] D0 전부 끝"
