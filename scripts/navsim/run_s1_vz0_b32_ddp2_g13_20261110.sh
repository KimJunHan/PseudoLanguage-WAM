#!/bin/bash
# 수정(2026-11-10): 사용자 결정 "GPU0 학습을 GPU1+3 2장 × 32 로 옮깁니다(짧은 시험 뒤)" — GPU0 1 GPU(배치 32 × 누적 2) NAVSIM 1단계 본 학습을
#   GPU1+3 DDP2(GPU 당 배치 32 × 누적 1, configs/navsim/v2_teacher/stage1/train_e3_nuim_ddp2_gtfilt_vz0_b32.py)로 이어 학습한다.
#   재개 체크포인트 = tools/navsim/convert_1gpu_acc2_to_ddp2.py 로 바꾼 iter_<N/2>.pth + ema_iter_<N/2>.pth.
#   MODE=smoke: 변환본을 진단 폴더에 복사해 이어 학습, iter <N/2+60> 로그가 찍히면 PGID 로 멈춤(상태 로드·손실 연속성 확인용, 체크포인트 저장 없음).
#   MODE=main : 본 학습 폴더에서 이어 학습(이후 재개는 latest.pth).
#   사용: MODE=smoke|main START=11291 bash run_s1_vz0_b32_ddp2_g13_20261110.sh
set -u
R=/home1/irteam/data-vol1/src/HiP-AD_refactor; RN=hipad_navsim_laq_v2_teacher_stage1_e3_nuim_ddp2_gtfilt_vz0_b32
CFG=configs/navsim/v2_teacher/stage1/train_e3_nuim_ddp2_gtfilt_vz0_b32.py; PORT=29689   # 수정(2026-11-10): 검토 — 29687 은 run_v2_teacher_e3_nuim_gtfilt_vz0_20261109.sh 와 겹침. 29681·29683·29685·29687·29697 과 다른 값
MODE=${MODE:?smoke 또는 main}; START=${START:?변환된 iter}
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1; cd $R
export PYTHONPATH=. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_DEVICE_ORDER=PCI_BUS_ID   # 수정(2026-11-10): 검토 — nvidia-smi 유휴 검사와 CUDA_VISIBLE_DEVICES 번호를 같은 카드로
# 참고(검토): DDP 에서는 unified_decoder 의 reduce_mean(num_pos) 가 두 rank 합으로 정규화(1 GPU 는 micro-batch 단위) — 기댓값 같음, 가중 방식만 약간 다름.
PYB=$(dirname "$(command -v python)")
W=$R/results/$RN
case "$MODE" in
  smoke) S=$R/results/diag_navsim_ddp2_move_20261110/smoke; rm -rf $S; mkdir -p $S
         cp $W/iter_$START.pth $W/ema_iter_$START.pth $S/; WD=$S; RES=$S/iter_$START.pth ;;
  main)  WD=$W; if [ -e $W/latest.pth ]; then RES=$(readlink -f $W/latest.pth); else RES=$W/iter_$START.pth; fi ;;
  *) echo "MODE=$MODE"; exit 1 ;;
esac
n=$(basename $RES .pth); n=${n#iter_}; [ -f $(dirname $RES)/ema_iter_$n.pth ] || { echo "EMA 짝 없음: $RES"; exit 1; }
for g in 1 3; do [ -z "$(nvidia-smi -i $g --query-compute-apps=pid --format=csv,noheader)" ] || { echo "GPU$g 사용 중"; exit 1; }; done
L=$WD/train_stdout_$(date +%m%d_%H%M%S).log
CUDA_VISIBLE_DEVICES=1,3 OMP_NUM_THREADS=8 setsid "$PYB/torchrun" --nproc_per_node=2 --master_port=$PORT \
  tools/train.py $CFG --launcher pytorch --no-validate --work-dir $WD --seed 0 --resume-from $RES > $L 2>&1 < /dev/null &
P=$!; echo $P > $WD/train.pgid; echo "$(date '+%F %T') $MODE start GPU1,3 PGID $P resume $RES log $L" >> $WD/launcher.log
if [ $MODE = smoke ]; then
  T=$((START + 60))
  # 로그 간격과 무관하게 "Iter [k/" 의 k >= T 인 줄이 나오면 멈춤
  until [ "$(grep -ohE 'Iter \[[0-9]+/' $WD/2*.log 2>/dev/null | tr -dc '0-9\n' | sort -n | tail -1)" -ge $T ] 2>/dev/null || ! kill -0 $P 2>/dev/null; do sleep 20; done
  kill -0 $P 2>/dev/null && alive=1 || alive=0   # 수정(2026-11-10): 검토 — 목표 iter 전에 죽었는지 구분
  kill -TERM -- -$P 2>/dev/null; sleep 30; kill -KILL -- -$P 2>/dev/null; wait $P; rc=$?
  echo "$(date '+%F %T') smoke 끝(목표 iter 도달 시 살아 있었음=$alive, rc=$rc)" >> $WD/launcher.log
else
  wait $P; rc=$?; echo "$(date '+%F %T') train 프로세스 종료 rc=$rc" >> $WD/launcher.log
fi
