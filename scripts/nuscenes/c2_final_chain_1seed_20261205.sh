#!/bin/bash
# 수정(2026-12-05): V4HS_FAIL 뒤 동결 계획 분기("불통과 → 현 교사로 보류한 C2 최종 체인 즉시 재개") 실행 사본. 원본 = c2_final_chain_1seed_20261203.sh(무수정).
#   추가 등록 docs/c2_final_1seed_addendum_20261205.md(sha results/c2_final_1seed_20261203/addendum.sha256). 바뀐 것: 시작 전 등록 해시·V4HS_FAIL·추가 등록 해시 검사,
#   val 주 보고 = 기존 순차 규약(test_seq.py), 장면 초기화(test.py, 등록 원 규약)는 같은 체크포인트 부록 1 회, val 재측정 거부, 단일 시드 요약 도구. 학습 레시피·GPU 규칙은 등록 그대로.
# 신규(2026-12-03 19:4x): 사용자 결정 "3시드 절대 하지 마라 한 번만" — 단일 시드(0) 판(나중용, 보류; 새 사전 등록 필요). 원본 = c2_final_chain_20261203.sh.
# (원본 머리) 통합 C2 최종(C2-R + C2-RP + EntON + C3-E) 전체 train 학습·val 1 회 체인 — docs/c2_final_prereg_20261203.md
#   (sha results/c2_final_20261203/prereg.sha256). 사본으로 실행.
#   1 단계(전체 700 장면 train, GPU 2 장 우선) → EMA → 2 단계 → EMA → 전체 train 덤프 → MCMC 정답(v2.3) → MCMC SFT 시드 0/1/2
#   → EMA → val 1 회(장면 경계 초기화 규약, 결정적 커널, 사전 고정 rescore) → 계획 평가 → 요약(HiP-AD 논문 값·현재 모델과 나란히).
#   현재 모델 레시피와 같은 시드 구조(1·2 단계 1 회, MCMC SFT 3 시드). 선택 단계 없음.
#   GPU 2/3/0 의 빈 메모리만(GPU1 금지, v4H 교사 우선, 같은 GPU 에 10 분 안에 띄운 우리 작업이 있으면 기다림). 실패는 멈춤(건너뛰기 없음). STOP 지원.
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1 || exit 1
cd /home1/irteam/data-vol1/src/HiP-AD_refactor || exit 1
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONPATH=. OPENBLAS_CORETYPE=SkylakeX PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 HIPAD_ALLOW_GPU0=1
PYB=/home1/irteam/data-vol1/anaconda3/envs/hipad_bw/bin; PY=$PYB/python
R=results/c2_final_1seed_20261203; D=configs/nuscenes/dn_final/c2_final; TEST=$D/test.py
TESTS=$D/test_seq.py; DUMPCFG=$D/test.py; RREG=results/c2_final_20261203   # 수정(2026-12-05): 주 보고 = 순차 규약(test_seq), 덤프·부록 = 등록 test.py 그대로
S1P=hipad_nusc_c2final_stage1_ddp; S2P=hipad_nusc_c2final_stage2_ddp; S3=hipad_nusc_c2final_stage3_sft_mcmc
FIN1=results/hipad_nusc_c2final_stage1_final_ema.pth; FIN2=results/hipad_nusc_c2final_stage2_final_ema.pth; TGT=results/mcmc_sft/c2final_v23
NEED1=${NEED1:-44}; NEED2=${NEED2:-30}; NEEDE=${NEEDE:-30}; NEED3=${NEED3:-30}; MARGIN=${MARGIN:-8}; FALLBACK_H=${FALLBACK_H:-6}
mkdir -p $R
exec 9>"$R/.lock_driver"; flock -n 9 || { echo "이미 실행 중"; exit 1; }
LOG=$R/run.log; L() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $LOG >&2; }
die() { L "[중단] $*"; exit 1; }

free_gb() { nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits -i $1 | awk -F, '{printf "%d", ($1-$2)/1024}'; }
free_list() {   # free_list <need> → 조건 맞는 GPU 목록
    local need=$1 g now last out=(); now=$(date +%s)
    for g in 2 3 0; do last=0; [ -f $R/.launch_gpu$g ] && last=$(cat $R/.launch_gpu$g)
        [ $((now - last)) -ge 600 ] && [ "$(free_gb $g)" -ge $((need + MARGIN)) ] && out+=($g); done
    echo "${out[@]:-}"
}
acquire() {   # acquire <k> <need> [fallback_k after hours] → GPUS(쉼표)
    local k=$1 need=$2 t0; t0=$(date +%s)
    while :; do
        [ -f $R/STOP ] && { L "STOP"; exit 3; }
        exec 8>"$R/.lock_gpu"; flock 8
        local l; read -r -a l <<< "$(free_list $need)"
        local want=$k
        if [ -n "${3:-}" ] && [ $(( $(date +%s) - t0 )) -ge $((FALLBACK_H * 3600)) ]; then want=$3; fi
        if [ ${#l[@]} -ge $want ]; then
            local sel=("${l[@]:0:$want}") g; for g in "${sel[@]}"; do date +%s > $R/.launch_gpu$g; done
            flock -u 8; exec 8>&-; (IFS=,; echo "${sel[*]}"); return 0
        fi
        flock -u 8; exec 8>&-; sleep 300
    done
}
ndev() { echo $1 | tr ',' '\n' | wc -l; }

train() {   # train <cfg> <wd> <gpus> <max_iter> <port> [추가 인자]
    local cfg=$1 wd=$2 gpus=$3 mx=$4 port=$5; shift 5
    local n; n=$(ndev $gpus)
    mkdir -p $wd
    [ -f $wd/iter_$mx.pth ] && [ -f $wd/ema_iter_$mx.pth ] && return 0
    local args=(--no-validate --work-dir $wd --seed 0)
    [ -f $wd/latest.pth ] && args+=(--resume-from $wd/latest.pth)
    local tlog=$wd/train_stdout_$(date +%m%d_%H%M).log
    L "TRAIN $cfg → $wd GPU[$gpus]"
    if [ $n = 1 ]; then CUDA_VISIBLE_DEVICES=$gpus $PY tools/train.py $cfg "${args[@]}" "$@" > $tlog 2>&1
    else CUDA_VISIBLE_DEVICES=$gpus $PYB/torchrun --nproc_per_node=$n --master_port=$port tools/train.py $cfg --launcher pytorch "${args[@]}" "$@" > $tlog 2>&1; fi
    local rc=$?
    [ $rc = 0 ] && [ -f $wd/iter_$mx.pth ] && [ -f $wd/ema_iter_$mx.pth ] && return 0
    die "학습 실패 rc=$rc ($tlog) — 원인 확인 후 수동 재시작(재개 지원)"
}
ema() { [ -f $1/iter_$2_ema.pth ] || CUDA_VISIBLE_DEVICES="" $PY tools/ema_to_ckpt.py $1 $2 --config $3 >> $LOG 2>&1 || die "EMA 실패 $1"; }
link() { [ -L $1 ] || ln -s "$(basename $2)/iter_$3_ema.pth" $1 || die "링크 실패 $1"; L "링크 $1 → $(readlink $1)"; }

# 수정(2026-12-05): 시작 조건 — 등록 파일 해시 일치 ∧ V4HS_FAIL ∧ 추가 등록 해시 일치(불일치 → 시작 안 함)
sha256sum -c --quiet $RREG/prereg.sha256 >> $LOG 2>&1 || die "등록 파일 해시 불일치($RREG/prereg.sha256)"
[ -f results/teacher_v4hs_20261203/V4HS_FAIL ] || die "V4HS_FAIL 없음 — 분기 조건 아님"
[ -f $R/addendum.sha256 ] && sha256sum -c --quiet $R/addendum.sha256 >> $LOG 2>&1 || die "추가 등록 해시 없음/불일치"
L "시작 pid $$ (사전 등록 $(head -c 12 $RREG/prereg.sha256), 단일 시드 추가 등록 $(head -c 12 $R/addendum.sha256))"
# ---- 1 단계
if [ ! -e $FIN1 ]; then
    if [ -f $R/n1 ]; then N1=$(cat $R/n1); G=$(acquire $N1 $NEED1); else G=$(acquire 2 $NEED1 1); N1=$(ndev $G); echo $N1 > $R/n1; fi
    IT1=$((175600 / N1)); WD1=results/$S1P$N1
    train $D/stage1_train_ddp$N1.py $WD1 $G $IT1 30211
    ema $WD1 $IT1 $D/stage1_train_ddp$N1.py; link $FIN1 $WD1 $IT1
fi
# ---- 2 단계
if [ ! -e $FIN2 ]; then
    if [ -f $R/n2 ]; then N2=$(cat $R/n2); G=$(acquire $N2 $NEED2); else G=$(acquire 2 $NEED2 1); N2=$(ndev $G); echo $N2 > $R/n2; fi
    IT2=$((35160 / N2)); WD2=results/$S2P$N2
    train $D/stage2_train_ddp$N2.py $WD2 $G $IT2 30221
    ema $WD2 $IT2 $D/stage2_train_ddp$N2.py; link $FIN2 $WD2 $IT2
fi
# ---- 전체 train 덤프 → MCMC 정답
if [ ! -f $TGT/targets_mcmc.npz ]; then
    DUMP=results/hipad_nusc_c2final_stage2_ema_plan_scorer/dump_train; mkdir -p $(dirname $DUMP)
    G=$(acquire 1 $NEEDE); L "train 덤프 GPU$G"
    CUDA_VISIBLE_DEVICES=$G PLAN_SCORER_ALLOW_GPU=$G $PY tools/plan_scorer/dump_plan_feats.py $DUMPCFG $FIN2 --split train --out $DUMP --workers 8 \
        > $(dirname $DUMP)/dump_train.log 2>&1 || die "덤프 실패"
    INFO=$($PY -c "import json; print(json.load(open('$DUMP/manifest.json'))['ann_file'])") || die "manifest"
    CUDA_VISIBLE_DEVICES="" $PY tools/mcmc_sft/gen_mcmc_targets.py --dump $DUMP --info $INFO --out $TGT \
        --eps 0.5 --n_steps 10 --seed 20261105 --workers 24 --proposal smooth --corr_len_s 1.0 --speed_bins 0.5,3,6,9 \
        --no_reverse_m 0.05 > results/mcmc_sft/gen_c2final_v23.log 2>&1 || die "정답 생성 실패"
fi
# ---- MCMC SFT 3 시드 → val 1 회
seed() {
    local s=$1 wd=results/${S3}_s$1 out=results/eval_${S3}_s$1_val; exec 9>&-
    if [ ! -f $wd/iter_7032_ema.pth ]; then G=$(acquire 1 $NEED3); train $D/sft_mcmc.py $wd $G 7032 0 --seed $s; ema $wd 7032 $D/sft_mcmc.py; fi
    mkdir -p $out
    if [ ! -f $out/metrics_summary.json ]; then
        [ -f $R/val_use.jsonl ] && die "val 사용 기록이 이미 있음 — 재측정 금지(수동 확인)"   # 수정(2026-12-05): 두 번째 측정 거부
        G=$(acquire 1 $NEEDE)
        echo "{\"seed\": $s, \"protocol\": \"sequential_headline\", \"time\": \"$(date '+%F %T')\", \"checkpoint\": \"$wd/iter_7032_ema.pth\", \"out\": \"$out\"}" >> $R/val_use.jsonl
        L "시드 $s val 1 회 GPU$G"
        CUDA_VISIBLE_DEVICES=$G HIPAD_DAF_DETERMINISTIC=1 $PY tools/test.py $TESTS $wd/iter_7032_ema.pth --eval bbox --out $out/results.pkl \
            --cfg-options evaluation.jsonfile_prefix=$out cudnn_benchmark=False > $out/eval_$(date +%m%d_%H%M).log 2>&1 || die "val 실패 s$s"
        [ -f $out/metrics_summary.json ] || die "metrics_summary.json 없음 s$s"
    fi
    [ -f $out/planning_nusc.json ] || CUDA_VISIBLE_DEVICES="" $PY tools/eval_nusc_planning.py $TESTS $out/results.pkl --out $out/planning_nusc.json > $out/planning_eval.log 2>&1 || die "계획 평가 실패 s$s"
    # 수정(2026-12-05): 부록 — 같은 체크포인트, 장면 초기화 규약(등록 원 config test.py) 1 회
    local outr=${out}_scenereset; mkdir -p $outr
    if [ ! -f $outr/metrics_summary.json ]; then
        grep -q scenereset_appendix $R/val_use.jsonl && die "부록 val 사용 기록이 이미 있음 — 재측정 금지(수동 확인)"
        G=$(acquire 1 $NEEDE)
        echo "{\"seed\": $s, \"protocol\": \"scenereset_appendix\", \"time\": \"$(date '+%F %T')\", \"checkpoint\": \"$wd/iter_7032_ema.pth\", \"out\": \"$outr\"}" >> $R/val_use.jsonl
        L "시드 $s 부록(장면 초기화) val GPU$G"
        CUDA_VISIBLE_DEVICES=$G HIPAD_DAF_DETERMINISTIC=1 $PY tools/test.py $TEST $wd/iter_7032_ema.pth --eval bbox --out $outr/results.pkl \
            --cfg-options evaluation.jsonfile_prefix=$outr cudnn_benchmark=False > $outr/eval_$(date +%m%d_%H%M).log 2>&1 || die "부록 val 실패 s$s"
        [ -f $outr/metrics_summary.json ] || die "부록 metrics_summary.json 없음 s$s"
    fi
    [ -f $outr/planning_nusc.json ] || CUDA_VISIBLE_DEVICES="" $PY tools/eval_nusc_planning.py $TEST $outr/results.pkl --out $outr/planning_nusc.json > $outr/planning_eval.log 2>&1 || die "부록 계획 평가 실패 s$s"
    L "시드 $s 끝"
}
P=(); for s in 0; do ( seed $s ) & P+=($!); sleep 20; done   # 수정: 단일 시드
rc=0; for p in "${P[@]}"; do wait $p || rc=1; done
[ $rc = 0 ] || die "시드 일부 실패"
# 수정(2026-12-05): 단일 시드·규약별 요약 사본(원 도구는 3 시드 전제·해시 고정)
$PY tools/c2_r/summary_final_1seed.py >> $LOG 2>&1 || die "요약 실패"
L "끝 → $R/summary_final.txt"
