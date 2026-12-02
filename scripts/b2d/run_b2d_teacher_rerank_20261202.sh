#!/bin/bash
# 신규(2026-12-02): B2D 교사 재선택 머리 — 사전 등록 docs/b2d_teacher_rerank_20261202.md 순서대로 실행.
#   단계: (CPU) 의존물 대기(행동 머리 act_s0_{train,val}.npz · 교사 토큰 DONE) → 사전 등록 해시 확인 → prep train·val → 단위 시험
#         (GPU2, RUN_GPU=1 일 때만) select 9 → final 9 → judge 1 회.  GPU1(CARLA) 금지. 폐쇄 루프는 이 스크립트에 없다(승인 뒤 별도).
#   실행은 사본으로(results/b2d_teacher_rerank_20261202/run.<시각>.sh). STOP 파일이면 새 단계를 시작하지 않음. 실패 = 멈춤(재시도 없음).
#   OPENBLAS_CORETYPE=SkylakeX 필수(이 서버 OpenBLAS 행렬곱 오류 — common_b2d 가 import 때 자체 시험으로 확인).
set -u; set -o pipefail
R=/home1/irteam/data-vol1/src/HiP-AD_refactor
cd $R
source /home1/irteam/data-vol1/hipad_env.sh > /dev/null 2>&1 || { echo "hipad_env.sh 실패"; exit 1; }
cd $R
export PYTHONPATH=. CUDA_DEVICE_ORDER=PCI_BUS_ID OPENBLAS_CORETYPE=SkylakeX OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
W=results/b2d_teacher_rerank_20261202; A=results/b2d_action_head_20261202; LOG=$W/run.log; STOP=$W/STOP
RUN_GPU=${RUN_GPU:-0}
PY=/home1/irteam/data-vol1/anaconda3/envs/hipad_bw/bin/python
mkdir -p $W
log() { echo "[$(date '+%F %T')] [B2D 재선택] $*" | tee -a "$LOG"; }
if [ "${RUN_COPY:-0}" != 1 ]; then
    cp_=$W/run.$(date +%m%d_%H%M%S).sh; cp "$(readlink -f "$0")" "$cp_"; RUN_COPY=1 exec bash "$cp_" "$@"
fi
exec 8>"$W/.run.lock"; flock -n 8 || { echo "이미 실행 중"; exit 1; }
stopchk() { [ -f "$STOP" ] && { log "STOP → 중지"; exit 3; }; return 0; }
want=$(cut -d' ' -f1 $W/prereg.sha256); got=$(sha256sum docs/b2d_teacher_rerank_20261202.md | cut -d' ' -f1)
[ "$want" = "$got" ] || { log "사전 등록 해시 불일치 → 중지"; exit 4; }
until [ -f $A/act_s0_train.npz ] && [ -f $A/act_s0_val.npz ] && [ -f $W/teacher/DONE ]; do
    stopchk; log "대기: act_s0 train/val $(ls $A/act_s0_*.npz 2>/dev/null | wc -l)/2, 교사 토큰 $([ -f $W/teacher/DONE ] && echo 완료 || echo 진행)"; sleep 600
done
for sp in train val; do
    stopchk
    if [ -f $W/prep_s0_$sp.npz ]; then log "prep $sp 있음 → 재사용"; continue; fi
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 $PY tools/b2d_teacher_rerank/prep_rerank_b2d.py --split $sp --workers 16 >> $W/prep_$sp.log 2>&1 \
        || { log "prep $sp 실패(로그 $W/prep_$sp.log) → 중지"; exit 5; }
    log "$(tail -1 $W/prep_$sp.log | cut -c1-400)"
done
CUDA_VISIBLE_DEVICES="" $PY tools/b2d_teacher_rerank/test_cpu.py >> $W/test_cpu.log 2>&1 || { log "단위 시험 실패 → 중지"; exit 6; }
log "PREP_DONE"
[ "$RUN_GPU" = 1 ] || { log "RUN_GPU=0 → GPU 단계(select/final/judge)는 승인 뒤 RUN_GPU=1 로"; exit 0; }
# 수정(2026-12-02 17시대, 조정자 승인 전달): GPU2(B2D 전용) 우선 — 여유 ≥ 30 GB·CarlaUE4 없음을 최대 30 분 기다리고, 그래도 부족하면 GPU3 → GPU0 중 여유 있는 곳. GPU1 은 절대 안 씀.
gpu_free() { nvidia-smi -i $1 --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }
gpu_ok() { local f c; f=$(gpu_free $1); c=$(nvidia-smi -i $1 | grep -c CarlaUE4); [ "$f" -ge $(( 30 * 1024 )) ] && [ "$c" = 0 ]; }
GPU=""; waited=0
while [ -z "$GPU" ]; do
    stopchk
    if gpu_ok 2; then GPU=2
    elif [ $waited -ge 1800 ]; then for g in 3 0; do gpu_ok $g && { GPU=$g; break; }; done
    fi
    [ -n "$GPU" ] || { log "GPU2 여유 $(gpu_free 2) MiB(필요 30 GB) — 대기 ${waited}s"; sleep 300; waited=$((waited + 300)); }
done
[ "$GPU" = 1 ] && { log "GPU1 금지"; exit 2; }
[ "$GPU" = 0 ] && export HIPAD_ALLOW_GPU0=1
log "GPU 단계 시작: GPU$GPU (여유 $(gpu_free $GPU) MiB)"
for s in 0 1 2; do for arm in G S O; do
    stopchk
    [ -f $W/choice_s${s}_$arm.json ] || { CUDA_VISIBLE_DEVICES=$GPU RERANK_ALLOW_GPU=$GPU $PY tools/b2d_teacher_rerank/head_b2d.py select $s $arm >> $W/head_select_s$s.log 2>&1 \
        || { log "select s$s $arm 실패 → 중지"; exit 7; }; }
    log "$(grep "\[select s$s $arm\]" $W/head_select_s$s.log | tail -1 | cut -c1-300)"
done; done
for s in 0 1 2; do for arm in G S O; do
    stopchk
    [ -f $W/final_s${s}_$arm.npz ] || { CUDA_VISIBLE_DEVICES=$GPU RERANK_ALLOW_GPU=$GPU $PY tools/b2d_teacher_rerank/head_b2d.py final $s $arm >> $W/head_final_s$s.log 2>&1 \
        || { log "final s$s $arm 실패 → 중지"; exit 8; }; }
done; done
stopchk
CUDA_VISIBLE_DEVICES=$GPU RERANK_ALLOW_GPU=$GPU $PY tools/b2d_teacher_rerank/head_b2d.py judge >> $W/judge.log 2>&1 || { log "judge 실패 → 중지"; exit 9; }
log "$(grep -E 'PASS|FAIL' $W/judge.log | tail -1 | cut -c1-500)"
log "DONE"
