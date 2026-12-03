#!/bin/bash
# 수정(2026-12-03): 새 파일 — 장면 경계 초기화 재기준 B 단계(전수 기록 6 개가 끝난 뒤): 교사 재선택 머리(prep → select → final → judge,
#   tools/nusc_teacher_rerank/head.py 원본, RERANK_W 로 폴더만 바꿈) → 선택 스택 v3 입력(D·EC·kin·head OOF·CTX) → v3 grid/choose/대조/judge.
#   절차·격자·규칙은 등록 문서(docs/teacher_linked_splat_meanflow_20261201.md §7.4, docs/selstack_unify_20261202.md §3·§6, docs/selstack_nusc_v3_20261203.md)
#   그대로. 다른 점: 입력 기록이 장면 초기화 규약이고, 결과 폴더가 results/rebaseline_scenereset_20261203/ 이다. 실행은 사본으로.
# 사용: setsid nohup bash <사본> <GPU> > results/rebaseline_scenereset_20261203/logs/phaseB.log 2>&1 < /dev/null &
source /home1/irteam/data-vol1/hipad_env.sh > /dev/null 2>&1 || { echo "hipad_env.sh 실패"; exit 1; }
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
set -u; set -o pipefail
G=${1:?GPU}
[ "$G" = 1 ] && { echo "GPU1 금지"; exit 1; }
REB=results/rebaseline_scenereset_20261203; RW=$REB/rerank; SN=$REB/selstack/nusc; L=$REB/logs
PY=/home1/irteam/data-vol1/anaconda3/envs/hipad_bw/bin/python
T=tools/rebaseline_scenereset/selstack
export PYTHONPATH=. OPENBLAS_CORETYPE=SkylakeX
log() { echo "[$(date '+%F %T')] $*" | tee -a $L/phaseB_steps.log; }
die() { log "실패: $*"; exit 1; }
gpu_env() { export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$G; [ "$G" = 0 ] && export HIPAD_ALLOW_GPU0=1; return 0; }
log "전수 기록 6 개 대기"
until [ -f $RW/dump_s0_train/dump.pt ] && [ -f $RW/dump_s1_train/dump.pt ] && [ -f $RW/dump_s2_train/dump.pt ] \
   && [ -f $RW/dump_s0_val/dump.pt ] && [ -f $RW/dump_s1_val/dump.pt ] && [ -f $RW/dump_s2_val/dump.pt ]; do
    grep -l "실패\|Traceback" $L/dump_*.log > /dev/null 2>&1 && die "전수 기록 실패 표시"
    sleep 120
done
log "prep(CPU)"
for s in 0 1 2; do
    for sp in train val; do
        [ -f $RW/prep_s${s}_$sp.npz ] && continue
        ( CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 nice -n 10 $PY tools/nusc_teacher_rerank/prep.py --seed $s --split $sp --workers 12 \
            --dump $RW/dump_s${s}_$sp/dump.pt --out $RW/prep_s${s}_$sp.npz > $L/prep_s${s}_$sp.log 2>&1 ) &
    done
    wait
    for sp in train val; do [ -f $RW/prep_s${s}_$sp.npz ] || die "prep s$s $sp"; log "$(tail -1 $L/prep_s${s}_$sp.log)"; done
done
gpu_env
export RERANK_W=$(realpath $RW) RERANK_ALLOW_GPU=$G OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
for cmd in select final; do
    log "머리 $cmd (시드 3 개 동시, 군 G/S/O 차례)"
    PIDS=()
    for s in 0 1 2; do
        ( for arm in G S O; do
              [ $cmd = select ] && [ -f $RW/choice_s${s}_$arm.json ] && continue
              [ $cmd = final ] && [ -f $RW/final_s${s}_$arm.npz ] && continue
              $PY tools/nusc_teacher_rerank/head.py $cmd $s $arm >> $L/head_${cmd}_s$s.log 2>&1 || exit 1
          done ) & PIDS+=($!)
    done
    rc=0; for p in "${PIDS[@]}"; do wait $p || rc=1; done
    [ $rc = 0 ] || die "머리 $cmd"
done
CUDA_VISIBLE_DEVICES="" $PY tools/nusc_teacher_rerank/head.py judge > $L/head_judge.log 2>&1 || die "머리 judge"
log "머리 judge: $(tail -1 $L/head_judge.log)"
log "선택 스택 입력(D·EC·kin)"
source scripts/navsim/navsim_env.sh > /dev/null 2>&1
job() { local s=$1 sp=$2
    ( source /home1/irteam/data-vol1/hipad_env.sh > /dev/null 2>&1; CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 nice -n 10 $PY $T/adapters/nusc.py --seed $s --split $sp ) || return 1
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 nice -n 10 $NAVSIM_PY $T/adapters/ec_pdm.py --D $SN/D_s${s}_$sp.npz --workers 6 || return 1
    ( source /home1/irteam/data-vol1/hipad_env.sh > /dev/null 2>&1; CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 nice -n 10 $PY $T/run_nusc.py kin $s $sp ) || return 1
}
PIDS=()
for s in 0 1 2; do for sp in val train; do job $s $sp > $L/ss_prep_s${s}_$sp.log 2>&1 & PIDS+=($!); done; done
rc=0; for p in "${PIDS[@]}"; do wait $p || rc=1; done
[ $rc = 0 ] || die "선택 스택 입력"
source /home1/irteam/data-vol1/hipad_env.sh > /dev/null 2>&1
gpu_env
log "머리 OOF(train)"
for s in 0 1 2; do OMP_NUM_THREADS=8 $PY $T/adapters/nusc_head_oof.py --seed $s > $L/head_oof_s$s.log 2>&1 || die "head_oof s$s"; log "$(tail -1 $L/head_oof_s$s.log | cut -c1-300)"; done
log "CTX"
for s in 0 1 2; do for sp in train val; do CUDA_VISIBLE_DEVICES="" $PY $T/adapters/nusc_ctx.py --seed $s --split $sp > $L/ctx_s${s}_$sp.log 2>&1 || die "ctx s$s $sp"; done; done
V=$REB/selstack_v3
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=16 MKL_NUM_THREADS=16
log "v3 grid"
for k in 3 10 30; do nice -n 10 $PY $T/run_nusc_v3.py grid $k > $V/grid_k$k.log 2>&1 & done
wait
for k in 3 10 30; do [ -f $V/grid_k$k.json ] || die "grid κ$k"; done
$PY $T/run_nusc_v3.py choose > $V/choose.log 2>&1 || die "choose"
log "v3 choose: $(tail -1 $V/choose.log | cut -c1-400)"
for c in lang_shuf lang_off; do nice -n 10 $PY $T/run_nusc_v3.py contrast $c > $V/contrast_$c.log 2>&1 & done
wait
for c in lang_shuf lang_off; do [ -f $V/contrast_$c.json ] || die "contrast $c"; done
export OMP_NUM_THREADS=32 MKL_NUM_THREADS=32
$PY $T/run_nusc_v3.py judge > $V/judge.log 2>&1 || die "v3 judge"
log "v3 judge 끝"
log "PHASEB_DONE"
