#!/bin/bash
# 신규(2026-12-02): B2D 모드 선택 splat 연결 — 개방 루프 val 1 회(사전 등록 docs/b2d_splat_select_prereg_20261202.md).
#   단계: 사전 등록 해시 확인 → GPU(여유 ≥ 30 GB, CarlaUE4 없음; GPU2 → GPU0 순, GPU1 금지) → 결정적 추론(tools/test.py) → 요약 → 판정 1 회.
#   실행은 사본(results/splat_unify_20261202/run_b2d_openloop.<시각>.sh), flock, STOP 파일이면 중지, 실패 = 멈춤(재시도 없음).
set -u; set -o pipefail
R=/home1/irteam/data-vol1/src/HiP-AD_refactor
cd $R
source /home1/irteam/data-vol1/hipad_env.sh > /dev/null 2>&1 || { echo "hipad_env.sh 실패"; exit 1; }
cd $R
W=results/splat_unify_20261202; OUT=$W/b2d_openloop; LOG=$W/b2d_openloop.log; STOP=$W/STOP
CFG=configs/splat_unify/b2d_test_e3_nuim_splat.py
CKPT=results/b2d_grpo_20261112/runs/full_s0/final_ema.pth
PY=/home1/irteam/data-vol1/anaconda3/envs/hipad_bw/bin/python
mkdir -p $W
log() { echo "[$(date '+%F %T')] [B2D splat 선택] $*" | tee -a "$LOG"; }
if [ "${RUN_COPY:-0}" != 1 ]; then
    cp_=$W/run_b2d_openloop.$(date +%m%d_%H%M%S).sh; cp "$(readlink -f "$0")" "$cp_"; RUN_COPY=1 exec bash "$cp_" "$@"
fi
exec 8>"$W/.b2d_openloop.lock"; flock -n 8 || { echo "이미 실행 중"; exit 1; }
stopchk() { [ -f "$STOP" ] && { log "STOP → 중지"; exit 3; }; return 0; }
want=$(cut -d' ' -f1 $W/b2d_prereg.sha256); got=$(sha256sum docs/b2d_splat_select_prereg_20261202.md | cut -d' ' -f1)
[ "$want" = "$got" ] || { log "사전 등록 해시 불일치 → 중지"; exit 4; }
[ -f $W/b2d_judge.json ] && { log "판정 이미 있음 → 중지(1 회)"; exit 5; }
gpu_free() { nvidia-smi -i $1 --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }
gpu_ok() { local f c; f=$(gpu_free $1); c=$(nvidia-smi -i $1 | grep -c CarlaUE4); [ "$f" -ge $(( 30 * 1024 )) ] && [ "$c" = 0 ]; }
if [ ! -f $OUT/.infer_done ]; then
    GPU=""
    while [ -z "$GPU" ]; do
        stopchk
        for g in 2 0; do gpu_ok $g && { GPU=$g; break; }; done
        [ -n "$GPU" ] || { log "GPU2·GPU0 여유 부족($(gpu_free 2)/$(gpu_free 0) MiB) — 5 분 뒤"; sleep 300; }
    done
    [ "$GPU" = 1 ] && { log "GPU1 금지"; exit 2; }
    [ "$GPU" = 0 ] && export HIPAD_ALLOW_GPU0=1
    export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=8 PYTHONPATH=.
    log "추론 시작: GPU$GPU (여유 $(gpu_free $GPU) MiB), cfg $CFG, ckpt $CKPT"
    mkdir -p $OUT
    HIPAD_DAF_DETERMINISTIC=1 $PY tools/test.py $CFG $CKPT --eval bbox --out $OUT/results.pkl \
        --cfg-options evaluation.jsonfile_prefix=$OUT cudnn_benchmark=False > $OUT/eval.log 2>&1 \
        || { log "추론 실패(로그 $OUT/eval.log) → 중지"; exit 6; }
    [ -f $OUT/results.pkl ] || { log "results.pkl 없음 → 중지"; exit 6; }
    touch $OUT/.infer_done
    log "추론 끝"
fi
stopchk
export CUDA_VISIBLE_DEVICES="" PYTHONPATH=.
$PY tools/b2d/summarize_openloop_plan.py $OUT/results.pkl --out $OUT/plan_b2d.json > /dev/null 2>&1 || { log "요약 실패 → 중지"; exit 7; }
$PY tools/splat_unify/b2d_openloop_judge.py --new $OUT/results.pkl --out $W/b2d_judge.json > $W/b2d_judge.log 2>&1 || { log "판정 실패(로그 $W/b2d_judge.log) → 중지"; exit 8; }
log "판정 끝: $(python3 -c "import json;d=json.load(open('$W/b2d_judge.json'));print('dL2 %+.4f CI %s dcol %+.4f%%p CI %s 비열등 %s 모드변경 %.3f 정지 %.4f→%.4f'%(d['dL2_avg'],[round(x,4) for x in d['dL2_ci95']],d['dcol_avg_pct'],[round(x,4) for x in d['dcol_ci95']],d['noninferior'],d['mode_changed_frac'],d['stop_gate_frac_base'],d['stop_gate_frac_new']))")"
log "DONE"
