#!/bin/bash
# 수정(2026-12-05): 사용자 결정(12-05) NAVSIM 현 교사 통합 C2 최종 단일 시드 사슬 — 새 파일(사본으로 실행: *.run_<시각>.sh).
#   사전 등록 docs/c2_final_navsim_prereg_20261205.md(sha results/c2_final_navsim_20261205/prereg.sha256 — 불일치면 시작 안 함).
#   1 단계(처음부터, 87,102 iter, GPU 1 장) → EMA → 2 단계(129,060 iter) → EMA → navtrain 덤프 → MCMC 정답(NAVSIM 현행 절차·기본 인자)
#   → MCMC SFT 시드 0(25,812 iter) → EMA → SFT_DONE. GRPO·선택 스택 재적합·held 판정은 등록 §4 의 고정 절차(별도 사슬, SFT 끝나기 전 작성).
#   GPU: 0(HIPAD_ALLOW_GPU0=1) 우선. GPU2·3 은 nuScenes C2 사슬(c2_final_chain_1seed_20261205) 운전 프로세스가 없을 때만 후보. GPU1 절대 금지.
#   실패는 멈춤(건너뛰기 없음). STOP 파일 지원. 재개: 같은 사본 재실행(학습은 latest.pth 에서 이어 감).
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1 || exit 1
cd /home1/irteam/data-vol1/src/HiP-AD_refactor || exit 1
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONPATH=. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 HIPAD_ALLOW_GPU0=1
unset HIPAD_DAF_DETERMINISTIC
PYB=/home1/irteam/data-vol1/anaconda3/envs/hipad_bw/bin; PY=$PYB/python
R=results/c2_final_navsim_20261205; D=configs/navsim/c2_final_20261205
S1=results/hipad_navsim_c2final_stage1_ddp1; S2=results/hipad_navsim_c2final_stage2_ddp1; S3=results/hipad_navsim_c2final_stage3_sft_mcmc_s0
FIN1=results/hipad_navsim_c2final_stage1_final_ema.pth; FIN2=results/hipad_navsim_c2final_stage2_final_ema.pth
FIN3=results/hipad_navsim_c2final_sft_s0_final_ema.pth
IT1=87102; IT2=129060; IT3=25812
DUMP=results/mcmc_sft_navsim/dump_navtrain_c2final_20261205; TGT=results/mcmc_sft_navsim/c2final_20261205
NAVTRAIN_INFO=data/infos/navsim_20261019/navsim_navtrain.pkl
NEED1=${NEED1:-64}; NEED2=${NEED2:-40}; NEEDD=${NEEDD:-30}; MARGIN=${MARGIN:-8}
mkdir -p $R
exec 9>"$R/.lock_driver"; flock -n 9 || { echo "이미 실행 중"; exit 1; }
LOG=$R/run.log; L() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $LOG >&2; }
die() { L "[중단] $*"; exit 1; }

free_gb() { nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits -i $1 | awk -F, '{printf "%d", ($1-$2)/1024}'; }
nusc_alive() { pgrep -f "c2_final_chain_1seed_20261205" >/dev/null; }
acquire() {   # acquire <need_gb> → GPU 번호(GPU0 우선; GPU2·3 은 nuScenes 사슬이 끝난 뒤에만; GPU1 금지)
    local need=$1 g cands
    while :; do
        [ -f $R/STOP ] && { L "STOP"; exit 3; }
        cands="0"; nusc_alive || cands="0 2 3"
        for g in $cands; do
            [ "$g" = 1 ] && continue
            if [ "$(free_gb $g)" -ge $((need + MARGIN)) ]; then echo $g; return 0; fi
        done
        sleep 300
    done
}
allow_env() { [ "$1" = 0 ] && echo "HIPAD_ALLOW_GPU0=1" || echo "C2NAV_ALLOW_GPU=$1"; }

train() {   # train <cfg> <wd> <gpu> <max_iter> [추가 인자]
    local cfg=$1 wd=$2 g=$3 mx=$4; shift 4
    mkdir -p $wd
    [ -f $wd/iter_$mx.pth ] && [ -f $wd/ema_iter_$mx.pth ] && return 0
    local args=(--no-validate --work-dir $wd --seed 0)
    [ -f $wd/latest.pth ] && args+=(--resume-from $wd/latest.pth)
    local tlog=$wd/train_stdout_$(date +%m%d_%H%M).log
    L "TRAIN $cfg → $wd GPU$g"
    env CUDA_VISIBLE_DEVICES=$g $(allow_env $g) $PY -u tools/train.py $cfg "${args[@]}" "$@" > $tlog 2>&1
    local rc=$?
    [ $rc = 0 ] && [ -f $wd/iter_$mx.pth ] && [ -f $wd/ema_iter_$mx.pth ] && return 0
    die "학습 실패 rc=$rc ($tlog) — 원인 확인 후 수동 재시작(재개 지원)"
}
ema() { [ -f $1/iter_$2_ema.pth ] || CUDA_VISIBLE_DEVICES="" $PY tools/ema_to_ckpt.py $1 $2 --config $3 >> $LOG 2>&1 || die "EMA 실패 $1"; }
link() { [ -L $1 ] || ln -s "$(basename $2)/iter_$3_ema.pth" $1 || die "링크 실패 $1"; L "링크 $1 → $(readlink $1)"; }
chk() { CUDA_VISIBLE_DEVICES="" $PY tools/navsim/grpo/check_load.py --config "$1" --ckpt "$2" >> $LOG 2>&1 || die "엄격 적재 실패: $1 ← $2"; }

sha256sum -c --quiet $R/prereg.sha256 >> $LOG 2>&1 || die "사전 등록 해시 불일치($R/prereg.sha256)"
L "시작 pid $$ (사전 등록 $(head -c 12 $R/prereg.sha256))"
# ---- 1 단계(처음부터)
if [ ! -e $FIN1 ]; then
    G=$(acquire $NEED1); train $D/stage1_train_ddp1.py $S1 $G $IT1
    ema $S1 $IT1 $D/stage1_train_ddp1.py; link $FIN1 $S1 $IT1
fi
# ---- 2 단계
if [ ! -e $FIN2 ]; then
    G=$(acquire $NEED2); train $D/stage2_train_ddp1.py $S2 $G $IT2
    ema $S2 $IT2 $D/stage2_train_ddp1.py; link $FIN2 $S2 $IT2
fi
# ---- navtrain 덤프 → MCMC 정답(NAVSIM 현행 절차, 기본 인자)
if [ ! -f $TGT/.gen_done ]; then
    if [ ! -f $DUMP/.dump_done ]; then
        G=$(acquire $NEEDD); L "navtrain 덤프 GPU$G"; mkdir -p $DUMP
        env CUDA_VISIBLE_DEVICES=$G $(allow_env $G) $PY tools/navsim/c2_final/dump_plan_modes_navsim_c2.py $D/test_navtrain.py $FIN2 \
            --out $DUMP --workers 8 --scenes_per_shard 500 > $DUMP/dump_$(date +%m%d_%H%M).log 2>&1 || die "덤프 실패($DUMP)"
        touch $DUMP/.dump_done
    fi
    mkdir -p $TGT; L "MCMC 정답 생성(CPU 16)"
    ( source scripts/navsim/navsim_env.sh && export PYTHONPATH=. && \
      $NAVSIM_PY tools/mcmc_sft/gen_mcmc_targets_navsim.py --dump $DUMP --info $NAVTRAIN_INFO \
          --metric_cache "$NAVSIM_EXP_ROOT/metric_cache_navtrain" --out $TGT --arms mcmc --workers 16 \
    ) > $TGT/gen_$(date +%m%d_%H%M).log 2>&1 || die "정답 생성 실패($TGT)"
    $PY - $TGT <<'PYEOF' >> $LOG 2>&1 || die "정답 파일 검사 실패"
import sys, json, numpy as np
d = sys.argv[1]
for a in ["gt", "mcmc"]:
    z = np.load(f"{d}/targets_{a}.npz")
    assert not bool(z["smoke"]) and len(z["token"]) == 152495 and z["gt_ego_plan_sft_2hz"].shape == (152495, 8, 2), a
st = json.load(open(f"{d}/stats.json"))
assert not st["smoke"] and st["n_run"] == st["status_counts"]["chain"], st["status_counts"]
print("정답 파일 확인:", st["status_counts"], round(st["mcmc"]["accept_rate"], 3))
PYEOF
    touch $TGT/.gen_done
fi
# ---- MCMC SFT 시드 0
if [ ! -e $FIN3 ]; then
    chk $D/sft_mcmc.py $FIN2
    G=$(acquire $NEED2); train $D/sft_mcmc.py $S3 $G $IT3
    ema $S3 $IT3 $D/sft_mcmc.py; link $FIN3 $S3 $IT3
fi
L "SFT_DONE — 다음: 등록 §4 GRPO s0 → 선택 스택 재적합 → held 판정(별도 사슬)"
echo SFT_DONE >> $LOG
