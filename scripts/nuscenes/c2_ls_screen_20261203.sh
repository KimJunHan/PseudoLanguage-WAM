#!/bin/bash
# 신규(2026-12-03): C2-LS 보류 장면 선별 — docs/c2_longstatic_prereg_20261203.md(sha results/c2_temporal_20261203/ls_prereg.sha256). 사본으로 실행.
#   ≈ 46 GPU-h(12 GPU-h 초과) → 코디네이터/사용자 확인 뒤에만 기동. T·S·O × 시드 0/1/2 학습(6 에폭) → 보류 175 장면 추론·CPU 평가·부분집합 AP → decide_ls.py.
#   GPU 2/3/0(HIPAD_ALLOW_GPU0=1) 중 여유 ≥ NEED+MARGIN GiB 에 동시 최대 MAXJ 개. GPU1 금지. 다른 작업 무간섭. 실패는 그 자리에서 멈춤. STOP = 새 작업 안 띄움.
source /home1/irteam/data-vol1/hipad_env.sh || exit 1
cd /home1/irteam/data-vol1/src/HiP-AD_refactor || exit 1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
R=results/c2_ls_20261203; C=configs/nuscenes/dn_final/c2_ls; mkdir -p $R
exec 7>"$R/.lock_driver"; flock -n 7 || { echo "이미 실행 중"; exit 1; }
LOG=$R/run.log; L() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $LOG; }
NEED=${NEED:-40}; MARGIN=${MARGIN:-8}; MAXJ=${MAXJ:-3}; IT=7908
free_gb() { nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits -i $1 | awk -F, '{printf "%d", ($1-$2)/1024}'; }
pick_gpu() { for g in 2 3 0; do [ "$(free_gb $g)" -ge $(( NEED + MARGIN )) ] && { echo $g; return; }; done; }
one() {   # one <arm> <seed> <gpu> — 학습 → 추론 → 평가 → 부분집합 AP (하위 셸)
    local a=$1 s=$2 g=$3 wd=$R/train_${1}_s$2 ev=$R/eval_${1}_s$2
    export CUDA_VISIBLE_DEVICES=$g; [ "$g" = 0 ] && export HIPAD_ALLOW_GPU0=1
    source scripts/common.sh; exec 7>&-
    if [ ! -f $wd/iter_$IT.pth ]; then run_train $C/s1_LS_$a.py $wd --seed $s || exit 1; fi
    [ -f $wd/iter_$IT.pth ] || exit 1
    if [ ! -f $ev/summary.json ]; then
        HIPAD_DAF_DETERMINISTIC=1 $PY tools/nusc_trainsub_eval.py infer $C/test_s1_LS_$a.py $wd/iter_$IT.pth --out $ev --scene_stride 4 || exit 1
        CUDA_VISIBLE_DEVICES="" $PY tools/nusc_trainsub_eval.py eval --out $ev || exit 1
    fi
    [ -f $ev/subset_ap.json ] || CUDA_VISIBLE_DEVICES="" $PY tools/c2_temporal/subset_ap.py $ev || exit 1
}
L "시작 pid $$ (사전 등록 $(cut -c1-12 results/c2_temporal_20261203/ls_prereg.sha256))"
declare -A PIDS
for s in 0 1 2; do for a in T S O; do
    [ -f $R/eval_${a}_s$s/subset_ap.json ] && continue
    while :; do
        [ -f $R/STOP ] && { L "STOP → 새 작업 안 띄움(돌던 것은 계속)"; wait; exit 3; }
        for p in "${!PIDS[@]}"; do kill -0 $p 2>/dev/null || { wait $p || { L "${PIDS[$p]} 실패 → 새 작업 중단"; wait; exit 1; }; L "${PIDS[$p]} 끝"; unset PIDS[$p]; }; done
        if [ ${#PIDS[@]} -lt $MAXJ ]; then g=$(pick_gpu); [ -n "$g" ] && break; fi
        sleep 120
    done
    L "$a s$s GPU$g"
    ( one $a $s $g ) > $R/job_${a}_s$s.log 2>&1 &
    PIDS[$!]="$a s$s"; sleep 600      # 학습 메모리가 잡힌 뒤 다음 선택
done; done
for p in "${!PIDS[@]}"; do wait $p || { L "${PIDS[$p]} 실패"; exit 1; }; L "${PIDS[$p]} 끝"; done
python tools/c2_temporal/decide_ls.py $R >> $LOG 2>&1 || { L "판정 실패"; exit 1; }
L "C2-LS 판정 끝 → $R/verdict_ls.json"
