#!/bin/bash
# 수정(2026-12-04 10시대): 추가 등록 D — GPU0 을 NAVSIM v4HS 교사 SFT 에 넘김(사용자 12-04 09:4x "권장안대로하자"). c2_final_v4hs_chain_20261204.sh(추가 등록 C 해시 고정) 사본. 바뀐 것만:
#   1 단계 GPU 0·2·3 → 2·3, config stage1_train_ddp2.py(2 × 24 × 누적 1 = 실효 48, 나머지 레시피 상속 그대로), 작업 폴더 *_stage1_ddp2, 대기 조건 GPU 2·3 기준,
#   acquire 후보 GPU 2·3 만(GPU0·1 을 잡지 않음), HIPAD_ALLOW_GPU0 해제, NEED1 = D 스모크 프로세스 최대 + 여유 8.
#   ★ BN 배치(GPU 별 16 → 24) 등 비트 등가가 아닌 점이 있어 1 단계 기동은 사용자 승인 표시 파일 $R/APPROVE_D 가 있을 때만(없으면 대기만 한다).
#   1 단계 직전 실제 config 로 6 iter 사전 스모크(GPU 2·3, 손실 유한·rc 0)를 자동 수행 — 실패하면 멈춤(우회 없음).
# 수정(2026-12-04): 추가 등록 C(교사 교체 v4H → v4HS, 사용자 결정 12-04) — c2_final_v4hgm_chain_20261203.sh(추가 등록 B 해시 고정) 사본. 바뀐 것만:
#   config = c2_final_v4hs(교사 캐시 laq_cache_v4hs), 실행 이름 v4hs, 결과 results/c2_final_v4hs_20261203, 캐시·판정 검사 check_ready_C.py(V4HS_PASS),
#   context 층 = results/teacher_v4hs_20261203/layer_select/selected_layer.json 의 selected_layer 가 laq_cache_v4hs/context/_meta.json layer 와 같아야 함,
#   τ = tau_v4HS_{A,B}.json → 기하 재구성 scripts/nuscenes/c2_final_v4hs_geom_20261203.sh(출력 results/c2_final_v4hs_20261203/geom), 추가 등록 C 해시 필요. 학생 레시피·문턱 그대로.
# 수정(2026-12-03 23시대): 추가 등록 B(학습형 지도 사전, 사용자 "A안도 지도 사전에 추가하자") — c2_final_v4hg_chain_20261203.sh(추가 등록 A 해시 고정) 사본.
#   config = c2_final_v4h_gm(디코더 *_LM + StashTeacherCamNusc), 실행 이름 v4hs, 결과 results/c2_final_v4hs_20261203, 추가 등록 B 해시(prereg_B.sha256) 필요.
# 신규(2026-12-03 22시대): 사용자 승인 "1 번은 그렇게 하고"(C2 교사 기하 사전 = v4H reghead 재구성), "2 번은 진행하지 않을 거다"(따뜻한 시작 없음).
#   = c2_final_v4h_chain_20261203.sh(해시 고정) 의 사본 + 추가 등록 A1(docs/c2_final_v4h_prereg_20261203.md 변경 기록): config = c2_final_v4h_g(기하만 교체), 실행 이름 v4hs,
#   기동 조건에 "v4H 기하 npz 완성" 추가 — V4H_PASS ∧ 캐시 완결이 되면 τ json 확인 뒤 CPU 기하 재구성(scripts/nuscenes/c2_final_v4h_geom_20261203.sh)을 자동 시작하고,
#   그 DONE ∧ GPU 0·2·3 ≥ NEED1 GB 두 번 연속일 때 1 단계(처음부터). 기하 재구성 실패 → 시작하지 않고 멈춤.
#   추가 등록 A2(추론 경량화 A: 학생 교사 입력 = context 만, 지도 사전 없음, 로더 LoadTeacherCacheNuscLightA*, 캐시 검사 check_ready_A.py)·
#   A3(reghead 은닉 300×256 을 C1 K/V 에 추가: QwenTokenAttnRH + LoadTeacherCacheNuscLightARH) 를 config(c2_final_v4h_g)로 반영.
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1 || exit 1
cd /home1/irteam/data-vol1/src/HiP-AD_refactor || exit 1
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONPATH=. OPENBLAS_CORETYPE=SkylakeX PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1; unset HIPAD_ALLOW_GPU0   # 수정(추가 등록 D): GPU0 사용 안 함
PYB=/home1/irteam/data-vol1/anaconda3/envs/hipad_bw/bin; PY=$PYB/python
R=results/c2_final_v4hs_20261203; RP=results/c2_final_v4h_20261203; D=configs/nuscenes/dn_final/c2_final_v4hs; TEST=$D/test_seq.py; GEO=$R/geom
S3=hipad_nusc_c2final_v4hs_stage3_sft_mcmc
WD1=results/hipad_nusc_c2final_v4hs_stage1_ddp2; IT1=58533; G1S=2,3; CFG1=$D/stage1_train_ddp2.py   # 수정(추가 등록 D): 3 장 → 2 장, max_iter 그대로
FIN1=results/hipad_nusc_c2final_v4hs_stage1_final_ema.pth; FIN2=results/hipad_nusc_c2final_v4hs_stage2_final_ema.pth; TGT=results/mcmc_sft/c2final_v4hs_v23
NEED1=${NEED1:-76};   # 수정(2026-12-04): 추가 등록 D 스모크(2 × 24) 프로세스 최대 67.3 GB + 여유 8 (종전 55 = B 스모크 3 × 16 46.5 + 8)
 NEED2=${NEED2:-30}; NEEDE=${NEEDE:-30}; NEED3=${NEED3:-30}; MARGIN=${MARGIN:-8}; FALLBACK_H=${FALLBACK_H:-6}
mkdir -p $R
exec 9>"$R/.lock_driver"; flock -n 9 || { echo "이미 실행 중"; exit 1; }
LOG=$R/run.log; L() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $LOG >&2; }
die() { L "[중단] $*"; exit 1; }
todo() { echo "- $(date '+%Y-%m-%d %H:%M') $*" >> TODO.md; }

free_gb() { nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits -i $1 | awk -F, '{printf "%d", ($1-$2)/1024}'; }
free_list() {
    local need=$1 g now last out=(); now=$(date +%s)
    for g in 2 3; do last=0;   # 수정(추가 등록 D): GPU0·1 은 후보에서 뺌
     [ -f $R/.launch_gpu$g ] && last=$(cat $R/.launch_gpu$g)
        [ $((now - last)) -ge 600 ] && [ "$(free_gb $g)" -ge $((need + MARGIN)) ] && out+=($g); done
    echo "${out[@]:-}"
}
acquire() {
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

[ -f $RP/prereg_A.sha256 ] || die "추가 등록 A(A1~A3) 해시 없음"
[ -f $RP/prereg_B.sha256 ] || die "추가 등록 B(학습형 지도 사전) 해시 없음"   # 수정(2026-12-03): 추가 등록 B
[ -f $RP/prereg_C.sha256 ] || die "추가 등록 C(교사 v4HS) 해시 없음"   # 수정(2026-12-04): 추가 등록 C
[ -f $RP/prereg_D.sha256 ] || die "추가 등록 D(GPU 2 장) 해시 없음"   # 수정(2026-12-04): 추가 등록 D
L "시작 pid $$ (사전 등록 $(head -c 12 $RP/prereg.sha256), 추가 등록 A $(head -c 12 $RP/prereg_A.sha256), 추가 등록 B $(head -c 12 $RP/prereg_B.sha256), 추가 등록 C $(head -c 12 $RP/prereg_C.sha256), 추가 등록 D $(head -c 12 $RP/prereg_D.sha256))"
# ---- 대기: v4HS 판정 + 캐시 + GPU 2·3 + 사용자 승인(APPROVE_D)
if [ ! -e $FIN1 ] && [ ! -f $WD1/latest.pth ]; then
    ok=0; last=""
    while :; do
        [ -f $R/STOP ] && { L "STOP"; exit 3; }
        msg=$($PY tools/c2_final_v4h/check_ready_C.py 2>&1); rc=$?
        if [ $rc = 2 ]; then L "v4HS 불통과 — 시작하지 않음: $msg"; echo "$msg" > $R/V4HS_FAIL; todo "통합 C2 최종 v4HS 판: v4HS 불통과로 시작 안 함($R/V4HS_FAIL)"; exit 2; fi
        if [ $rc = 3 ]; then L "캐시 이상 — 시작하지 않음: $msg"; echo "$msg" > $R/CACHE_BAD; exit 4; fi
        if [ $rc = 0 ]; then
            # 수정(2026-12-03): context 층은 train 전용 층 선택(8~28)으로 정한다 — 선택 결과 기록 $RP/context_layer.json({"layer": N, "selection_prereg_sha": ...})이
            #   있고 laq_cache_v4h/context/_meta.json 의 layer 와 같아야 한다(추가 등록 A 의 빈칸을 채운 뒤에만 기동).
            CL=$($PY -c "import json,sys; a=json.load(open('results/teacher_v4hs_20261203/layer_select/selected_layer.json')); m=json.load(open('data/nuscenes/laq_cache_v4hs/context/_meta.json')); print('OK' if int(a['selected_layer'])==int(m['layer']) else 'MISMATCH %s %s' % (a['selected_layer'], m['layer']))" 2>/dev/null || echo "NONE")
            if [ "$CL" != OK ]; then msg="$msg | context 층 선택 기록 대기($CL)"; [ "$msg" != "$last" ] && L "대기: $msg"; last=$msg; sleep 600; continue; fi
            if [ ! -f $GEO/DONE ]; then
                if grep -q "\[중단\]" $GEO/run.log 2>/dev/null; then L "기하 재구성 실패 — 시작하지 않음($GEO/run.log)"; todo "통합 C2 최종 v4HS 판: 기하 재구성 실패로 멈춤($GEO/run.log)"; exit 5; fi
                if [ -f results/teacher_v4hs_20261203/tau_v4HS_A.json ] && [ -f results/teacher_v4hs_20261203/tau_v4HS_B.json ] && ! ps -eo args | grep -q "[c]2_final_v4hs_geom_20261203"; then
                    L "기하 재구성 시작(CPU)"; MODE=real setsid nohup bash scripts/nuscenes/c2_final_v4hs_geom_20261203.sh > /dev/null 2>&1 < /dev/null &
                fi
                msg="$msg | 기하 재구성 대기"; [ "$msg" != "$last" ] && L "대기: $msg"; last=$msg; sleep 600; continue
            fi
            if [ ! -f $R/APPROVE_D ]; then msg="$msg | 1 단계 2 GPU(BN 배치 24) 사용자 승인 대기($R/APPROVE_D)"; [ "$msg" != "$last" ] && L "대기: $msg"; last=$msg; sleep 600; continue; fi   # 수정(추가 등록 D)
            f2=$(free_gb 2); f3=$(free_gb 3)   # 수정(추가 등록 D): GPU 2·3 만
            if [ $f2 -ge $NEED1 ] && [ $f3 -ge $NEED1 ]; then ok=$((ok + 1)); else ok=0; fi
            msg="$msg | 빈 GB 2:$f2 3:$f3 연속 $ok"
            [ $ok -ge 2 ] && { L "조건 충족: $msg"; break; }
        fi
        [ "$msg" != "$last" ] && L "대기: $msg"; last=$msg
        sleep 600
    done
    for g in 2 3; do date +%s > $R/.launch_gpu$g; done
    # 수정(추가 등록 D): 실제 config 로 6 iter 사전 스모크(결과 아님) — 실패 시 멈춤
    PS=$R/presmoke_D; mkdir -p $PS
    L "사전 스모크 GPU[$G1S] → $PS"
    CUDA_VISIBLE_DEVICES=$G1S $PYB/torchrun --nproc_per_node=2 --master_port=30233 tools/train.py $CFG1 --launcher pytorch --no-validate --work-dir $PS/wd --seed 0 \
        --cfg-options runner.max_iters=6 checkpoint_config.interval=100000 log_config.interval=1 > $PS/presmoke.log 2>&1 || die "사전 스모크 실패($PS/presmoke.log)"
    grep -q "Iter \[6/6\]" $PS/presmoke.log || die "사전 스모크 6 iter 미완료($PS/presmoke.log)"
    grep "Iter \[" $PS/presmoke.log | grep -qiE "loss: (nan|inf)" && die "사전 스모크 손실 비유한($PS/presmoke.log)"
    L "사전 스모크 통과: $(grep 'Iter \[6/6\]' $PS/presmoke.log | grep -oE 'time: [0-9.]+|memory: [0-9]+' | tr '\n' ' ')"
    todo "통합 C2 최종 v4HS 판 1 단계 기동(GPU $G1S, 2 × 24 실효 48, 추가 등록 D, $WD1)"
fi
# ---- 1 단계(GPU 2·3 고정, 추가 등록 D)
if [ ! -e $FIN1 ]; then
    train $CFG1 $WD1 $G1S $IT1 30231
    ema $WD1 $IT1 $CFG1; link $FIN1 $WD1 $IT1
fi
# ---- 2 단계(현재 레시피 ddp2; 6 시간 뒤 1 장 대체)
if [ ! -e $FIN2 ]; then
    if [ -f $R/n2 ]; then N2=$(cat $R/n2); G=$(acquire $N2 $NEED2); else G=$(acquire 2 $NEED2 1); N2=$(ndev $G); echo $N2 > $R/n2; fi
    IT2=$((35160 / N2)); WD2=results/hipad_nusc_c2final_v4hs_stage2_ddp$N2
    train $D/stage2_train_ddp$N2.py $WD2 $G $IT2 30241
    ema $WD2 $IT2 $D/stage2_train_ddp$N2.py; link $FIN2 $WD2 $IT2
fi
# ---- 전체 train 덤프(순차 규약, 현재 모델과 같음) → MCMC 정답(v2.3)
if [ ! -f $TGT/targets_mcmc.npz ]; then
    DUMP=results/hipad_nusc_c2final_v4hs_stage2_ema_plan_scorer/dump_train; mkdir -p $(dirname $DUMP)
    G=$(acquire 1 $NEEDE); L "train 덤프 GPU$G"
    CUDA_VISIBLE_DEVICES=$G PLAN_SCORER_ALLOW_GPU=$G $PY tools/plan_scorer/dump_plan_feats.py $TEST $FIN2 --split train --out $DUMP --workers 8 \
        > $(dirname $DUMP)/dump_train.log 2>&1 || die "덤프 실패"
    INFO=$($PY -c "import json; print(json.load(open('$DUMP/manifest.json'))['ann_file'])") || die "manifest"
    CUDA_VISIBLE_DEVICES="" $PY tools/mcmc_sft/gen_mcmc_targets.py --dump $DUMP --info $INFO --out $TGT \
        --eps 0.5 --n_steps 10 --seed 20261105 --workers 24 --proposal smooth --corr_len_s 1.0 --speed_bins 0.5,3,6,9 \
        --no_reverse_m 0.05 > results/mcmc_sft/gen_c2final_v4hs_v23.log 2>&1 || die "정답 생성 실패"
fi
# ---- MCMC SFT 시드 0 → val 1 회
wd=results/${S3}_s0; out=results/eval_${S3}_s0_val
if [ ! -f $wd/iter_7032_ema.pth ]; then G=$(acquire 1 $NEED3); train $D/sft_mcmc.py $wd $G 7032 0; ema $wd 7032 $D/sft_mcmc.py; fi
mkdir -p $out
if [ ! -f $out/metrics_summary.json ]; then
    [ -f $R/val_use.jsonl ] && die "val 사용 기록이 이미 있음 — 재측정 금지(수동 확인)"
    G=$(acquire 1 $NEEDE)
    echo "{\"seed\": 0, \"time\": \"$(date '+%F %T')\", \"checkpoint\": \"$wd/iter_7032_ema.pth\", \"out\": \"$out\"}" >> $R/val_use.jsonl
    L "val 1 회 GPU$G"
    CUDA_VISIBLE_DEVICES=$G HIPAD_DAF_DETERMINISTIC=1 $PY tools/test.py $TEST $wd/iter_7032_ema.pth --eval bbox --out $out/results.pkl \
        --cfg-options evaluation.jsonfile_prefix=$out cudnn_benchmark=False > $out/eval_$(date +%m%d_%H%M).log 2>&1 || die "val 실패"
    [ -f $out/metrics_summary.json ] || die "metrics_summary.json 없음"
fi
[ -f $out/planning_nusc.json ] || CUDA_VISIBLE_DEVICES="" $PY tools/eval_nusc_planning.py $TEST $out/results.pkl --out $out/planning_nusc.json > $out/planning_eval.log 2>&1 || die "계획 평가 실패"
$PY tools/c2_final_v4h/summary_final_v4hs.py >> $LOG 2>&1 || die "요약 실패"
todo "통합 C2 최종 v4HS 판 val 1 회 끝 → $R/summary_final.txt"
L "끝 → $R/summary_final.txt"
