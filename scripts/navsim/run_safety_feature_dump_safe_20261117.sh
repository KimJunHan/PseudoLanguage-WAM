#!/bin/bash
# 수정(2026-11-17): 안전 판정 채점기 특징 덤프 — safe-reward GRPO 최종 체크포인트용 신규 스크립트(run_safety_feature_dump_20261117.sh 복사, CK·출력만 다름).
#   GPU0 두 조각 병렬(데이터 워커 5 + 5 = 10). 창 = 같은 보류 5,000(tokens_5000) + 같은 학습 30,000(sha256 순 [5000, 35000)).
#   덤프가 끝나면 세 폴더 라벨 채점(score_modes.py, 워커 12)을 이어서 하고 SAFE_SAFETY_ALL_DONE 을 쓴다.
set -uo pipefail
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1
export HIPAD_DAF_DETERMINISTIC=1 CUDA_VISIBLE_DEVICES=0 HIPAD_ALLOW_GPU0=1
O=results/navsim_safety_scorer_safe_20261117
mkdir -p $O
CFG=configs/navsim/v2_teacher/stage2/test_e3_nuim_gtfilt_vz0_b32.py
CK=results/grpo_navsim_safe_20261116/runs/full_s0/final_ema.pth
HO=results/navsim_headroom_20261116/tokens_5000.npz
T="python tools/navsim/headroom/dump_eval_features.py $CFG $CK --heldout-tokens $HO --workers 5"
( $T --out $O/heldout_0_5000 --start 0 --count 5000 && $T --out $O/train_5000_17500 --start 5000 --count 12500 ) > $O/shard_a.log 2>&1 &
PA=$!
$T --out $O/train_17500_35000 --start 17500 --count 17500 > $O/shard_b.log 2>&1 &
PB=$!
wait $PA; RA=$?
wait $PB; RB=$?
echo "[$(date '+%F %T')] DUMP_DONE a=$RA b=$RB"
D="heldout_0_5000 train_5000_17500 train_17500_35000"
for d in $D; do [ -f $O/$d/DONE ] || { echo "[$(date '+%F %T')] $d DONE 없음 — 채점 중단"; exit 1; }; done
source scripts/navsim/navsim_env.sh
for d in $D; do
  [ -f $O/$d/score/scores.npz ] && continue
  $NAVSIM_PY tools/navsim/headroom/score_modes.py --modes $O/$d/modes.npz --out $O/$d/score --workers 12 > $O/$d.score.log 2>&1 \
    || { echo "[$(date '+%F %T')] 채점 실패 $d"; exit 1; }
done
echo "[$(date '+%F %T')] SAFE_SAFETY_ALL_DONE"
