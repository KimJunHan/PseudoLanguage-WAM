#!/bin/bash
# 수정(2026-12-06): B2D 현 교사 통합 C2 최종 단일 시드 사슬 — 새 파일(기동하지 않음; 기동은 사용자/코디네이터 승인 + 사전 등록 해시 고정 뒤, 사본으로 실행: *.run_<시각>.sh).
#   NAVSIM 사슬 scripts/navsim/c2_final_navsim_chain_20261205.sh 와 같은 구조. 사전 등록 docs/c2_final_b2d_prereg_20261206.md
#   (sha results/c2_final_b2d_20261206/prereg.sha256 — 없거나 불일치면 시작 안 함).
#   1 단계(처음부터, 176,064 iter, GPU 1 장) → EMA → 2 단계(176,064 iter) → EMA → train 덤프(현행 B2D 덤프 도구의 GPU 규칙 사본, test.py = box)
#   → MCMC 정답(gen_mcmc_targets_b2d.py 현행 기본 인자, CPU 16) → MCMC SFT 시드 0(35,212 iter) → EMA → SFT_DONE.
#   GRPO·최종 개방 루프(test_splat.py)·폐쇄 루프는 등록 §4 의 별도 사슬(SFT 끝나기 전 작성).
#   GPU: 1 만(CUDA_VISIBLE_DEVICES=1). 시작 조건 = 빈 메모리 ≥ 필요 + 여유, GPU1 에 CarlaUE4 없음. 다른 GPU 는 쓰지 않는다.
#   실패는 멈춤(건너뛰기 없음). STOP 파일 지원. 재개: 같은 사본 재실행(학습은 latest.pth 에서 이어 감).
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1 || exit 1
cd /home1/irteam/data-vol1/src/HiP-AD_refactor || exit 1
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONPATH=. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
unset HIPAD_DAF_DETERMINISTIC
PYB=/home1/irteam/data-vol1/anaconda3/envs/hipad_bw/bin; PY=$PYB/python
GPU=1
R=results/c2_final_b2d_20261206; D=configs/b2d/c2_final_20261206
S1=results/hipad_b2d_c2final_stage1_ddp1; S2=results/hipad_b2d_c2final_stage2_ddp1; S3=results/hipad_b2d_c2final_stage3_sft_mcmc_s0
FIN1=results/hipad_b2d_c2final_stage1_final_ema.pth; FIN2=results/hipad_b2d_c2final_stage2_final_ema.pth
FIN3=results/hipad_b2d_c2final_sft_s0_final_ema.pth
IT1=176064; IT2=176064; IT3=35212; N_TRAIN=234769
DUMP=results/mcmc_sft_b2d/dump_train_c2final_20261206; TGT=results/mcmc_sft_b2d/c2final_20261206
NEED1=${NEED1:-56}; NEED2=${NEED2:-40}; NEEDD=${NEEDD:-24}; MARGIN=${MARGIN:-8}
mkdir -p $R
exec 9>"$R/.lock_driver"; flock -n 9 || { echo "이미 실행 중"; exit 1; }
LOG=$R/run.log; L() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $LOG >&2; }
die() { L "[중단] $*"; exit 1; }

free_gb() { nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits -i $1 | awk -F, '{printf "%d", ($1-$2)/1024}'; }
carla_on_gpu() {   # GPU1 에 CarlaUE4 계산 프로세스가 있으면 0(참)
    local p; for p in $(nvidia-smi -i $1 --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do
        grep -qi carla /proc/$p/cmdline 2>/dev/null && return 0; done; return 1
}
acquire() {   # acquire <need_gb> — GPU1 만, 조건이 맞을 때까지 5 분 간격 대기
    local need=$1
    while :; do
        [ -f $R/STOP ] && { L "STOP"; exit 3; }
        if ! carla_on_gpu $GPU && [ "$(free_gb $GPU)" -ge $((need + MARGIN)) ]; then return 0; fi
        sleep 300
    done
}

train() {   # train <cfg> <wd> <max_iter> [추가 인자]
    local cfg=$1 wd=$2 mx=$3; shift 3
    mkdir -p $wd
    [ -f $wd/iter_$mx.pth ] && [ -f $wd/ema_iter_$mx.pth ] && return 0
    local args=(--no-validate --work-dir $wd --seed 0)
    [ -f $wd/latest.pth ] && args+=(--resume-from $wd/latest.pth)
    local tlog=$wd/train_stdout_$(date +%m%d_%H%M).log
    L "TRAIN $cfg → $wd GPU$GPU"
    env CUDA_VISIBLE_DEVICES=$GPU $PY -u tools/train.py $cfg "${args[@]}" "$@" > $tlog 2>&1
    local rc=$?
    [ $rc = 0 ] && [ -f $wd/iter_$mx.pth ] && [ -f $wd/ema_iter_$mx.pth ] && return 0
    die "학습 실패 rc=$rc ($tlog) — 원인 확인 후 수동 재시작(재개 지원)"
}
ema() { [ -f $1/iter_$2_ema.pth ] || CUDA_VISIBLE_DEVICES="" $PY tools/ema_to_ckpt.py $1 $2 --config $3 >> $LOG 2>&1 || die "EMA 실패 $1"; }
link() { [ -L $1 ] || ln -s "$(basename $2)/iter_$3_ema.pth" $1 || die "링크 실패 $1"; L "링크 $1 → $(readlink $1)"; }
chk() { CUDA_VISIBLE_DEVICES="" $PY tools/navsim/grpo/check_load.py --config "$1" --ckpt "$2" >> $LOG 2>&1 || die "엄격 적재 실패: $1 ← $2"; }

[ -f $R/prereg.sha256 ] || die "사전 등록 해시 없음($R/prereg.sha256) — 코디네이터 검토·고정 전 기동 금지"
sha256sum -c --quiet $R/prereg.sha256 >> $LOG 2>&1 || die "사전 등록 해시 불일치($R/prereg.sha256)"
L "시작 pid $$ (사전 등록 $(head -c 12 $R/prereg.sha256))"
# ---- 1 단계(처음부터; nuImages R50 백본 초기값 = 현행 B2D 1 단계, HiP-AD 공식 가중치 없음)
if [ ! -e $FIN1 ]; then
    acquire $NEED1; train $D/stage1_train_ddp1.py $S1 $IT1
    ema $S1 $IT1 $D/stage1_train_ddp1.py; link $FIN1 $S1 $IT1
fi
# ---- 2 단계
if [ ! -e $FIN2 ]; then
    acquire $NEED2; train $D/stage2_train_ddp1.py $S2 $IT2
    ema $S2 $IT2 $D/stage2_train_ddp1.py; link $FIN2 $S2 $IT2
fi
# ---- train 덤프 → MCMC 정답(현행 B2D 절차, 기본 인자)
if [ ! -f $TGT/.gen_done ]; then
    if [ ! -f $DUMP/.dump_done ]; then
        chk $D/test.py $FIN2
        acquire $NEEDD; L "train 덤프 GPU$GPU"; mkdir -p $DUMP
        env CUDA_VISIBLE_DEVICES=$GPU C2B2D_ALLOW_GPU=$GPU $PY tools/mcmc_sft/dump_plan_modes_b2d_c2.py $D/test.py $FIN2 \
            --split train --out $DUMP --workers 8 --runs_per_shard 200 > $DUMP/dump_$(date +%m%d_%H%M).log 2>&1 || die "덤프 실패($DUMP)"
        touch $DUMP/.dump_done
    fi
    mkdir -p $TGT; L "MCMC 정답 생성(CPU 16, nice 19)"
    CUDA_VISIBLE_DEVICES="" nice -n 19 $PY tools/mcmc_sft/gen_mcmc_targets_b2d.py --dump $DUMP --out $TGT --workers 16 \
        > $TGT/gen_$(date +%m%d_%H%M).log 2>&1 || die "정답 생성 실패($TGT)"
    $PY - $TGT $N_TRAIN <<'PYEOF' >> $LOG 2>&1 || die "정답 파일 검사 실패"
import sys, json, numpy as np
d, n = sys.argv[1], int(sys.argv[2])
z = np.load(f"{d}/targets_mcmc.npz")
assert not bool(z["smoke"]) and len(z["token"]) == n and z["gt_ego_plan_sft_2hz"].shape == (n, 6, 2), (z["gt_ego_plan_sft_2hz"].shape,)
assert np.isfinite(z["gt_ego_plan_sft_2hz"]).all()
st = json.load(open(f"{d}/stats.json"))
print("정답 파일 확인:", {k: st[k] for k in list(st)[:6]})
PYEOF
    touch $TGT/.gen_done
fi
# ---- MCMC SFT 시드 0
if [ ! -e $FIN3 ]; then
    chk $D/sft_mcmc.py $FIN2
    acquire $NEED2; train $D/sft_mcmc.py $S3 $IT3
    ema $S3 $IT3 $D/sft_mcmc.py; link $FIN3 $S3 $IT3
fi
L "SFT_DONE — 다음: 등록 §4 GRPO s0 → 개방 루프 val 1 회(test_splat.py) → 폐쇄 루프(별도 사슬·사용자 승인)"
echo SFT_DONE >> $LOG
