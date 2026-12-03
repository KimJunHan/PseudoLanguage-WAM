#!/bin/bash
# 신규(2026-12-03): C2-RP 계획 관문 체인 — docs/c2_rp_prereg_20261203.md(sha results/c2_rp_20261203/prereg.sha256). 사본으로 실행.
#   갈래 B(현재 모델) / RP(C2-R 1 단계 → C2-RP 2 단계) × 시드 0/1/2:
#   2 단계 6,000 iter → EMA → 판정용 175 장면 평가(정보) → 525 장면 train 덤프 → MCMC 정답(v2.3) → MCMC SFT 7,032 iter → EMA → 175 장면 평가(판정).
#   B s0/s1 2 단계는 기존 results/nusc_map_gap_gate_20261201 것을 그대로 쓴다(같은 config·레시피). RP 는 C2-R 1 단계 선별 체크포인트가 생기면 시작.
#   GPU 2/3/0(GPU1 금지) 중 여유 ≥ NEED+MARGIN GiB 일 때만, 같은 GPU 에 10 분 안에 띄운 우리 작업이 없을 때만 띄운다(다른 작업 무간섭, v4H 교사 우선).
#   실패는 그 갈래·시드에서 멈춘다(건너뛰지 않음). STOP 파일 = 새 단계 안 띄움.
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1 || exit 1
cd /home1/irteam/data-vol1/src/HiP-AD_refactor || exit 1
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONPATH=. OPENBLAS_CORETYPE=SkylakeX
PY=/home1/irteam/data-vol1/anaconda3/envs/hipad_bw/bin/python
R=results/c2_rp_20261203; C=configs/nuscenes/dn_final/c2_r; G=configs/nuscenes/dn_final/map_gap_gate
MG=results/nusc_map_gap_gate_20261201; CR=results/c2_r_20261203
TE_B=configs/nuscenes/v2_teacher/stage2/test_e3_nuim.py; TE_RP=$C/test_s2_RP.py
FIT=results/nusc_trainsub/stride4/fit/nuscenes_infos_fit_train.pkl
IT1=7908; IT2=6000; IT3=7032; MARGIN=${MARGIN:-8}
mkdir -p $R
exec 9>"$R/.lock_driver"; flock -n 9 || { echo "이미 실행 중"; exit 1; }
LOG=$R/run.log; L() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $LOG; }

free_gb() { nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits -i $1 | awk -F, '{printf "%d", ($1-$2)/1024}'; }
acquire() {   # acquire <need GB> → GPU (전역 잠금 아래에서 고르고 띄운 시각 기록)
    local need=$1 g now
    while :; do
        [ -f $R/STOP ] && { L "STOP"; exit 3; }
        exec 8>"$R/.lock_gpu"; flock 8
        now=$(date +%s)
        for g in 2 3 0; do
            local last=0; [ -f $R/.launch_gpu$g ] && last=$(cat $R/.launch_gpu$g)
            if [ $((now - last)) -ge 600 ] && [ "$(free_gb $g)" -ge $((need + MARGIN)) ]; then
                echo $now > $R/.launch_gpu$g; flock -u 8; exec 8>&-; echo $g; return 0
            fi
        done
        flock -u 8; exec 8>&-; sleep 300
    done
}
genv() { export CUDA_VISIBLE_DEVICES=$1; [ "$1" = 0 ] && export HIPAD_ALLOW_GPU0=1; export PLAN_SCORER_ALLOW_GPU=$1; }

held_eval() {   # held_eval <test cfg> <ckpt> <out>
    local te=$1 ck=$2 ev=$3 g
    [ -f $ev/summary.json ] && return 0
    g=$(acquire 30); genv $g; L "평가 $ev GPU$g"
    HIPAD_DAF_DETERMINISTIC=1 $PY tools/nusc_trainsub_eval.py infer $te $ck --out $ev --scene_stride 4 > $ev.infer.log 2>&1 || { L "추론 실패 $ev"; return 1; }
    CUDA_VISIBLE_DEVICES="" $PY tools/nusc_trainsub_eval.py eval --out $ev > $ev.eval.log 2>&1 || { L "평가 실패 $ev"; return 1; }
}

pipe() {   # pipe <B|RP> <seed> (하위 셸)
    local a=$1 s=$2 g te cfg2 ck1 wd2 ck2 dump tgt wd3 ck3
    exec 9>&-
    if [ $a = B ]; then te=$TE_B; cfg2=$G/s2_B.py; ck1=$MG/train_s1_B_s$s/iter_$IT1.pth; else te=$TE_RP; cfg2=$C/s2_RP.py; ck1=$CR/train_R_s$s/iter_$IT1.pth; fi
    # 2 단계
    if [ $a = B ] && [ -f $MG/train_s2_B_s$s/iter_${IT2}_ema.pth ]; then wd2=$MG/train_s2_B_s$s; else wd2=$R/train_s2_${a}_s$s; fi
    ck2=$wd2/iter_${IT2}_ema.pth
    if [ ! -f $ck2 ]; then
        until [ -f $ck1 ]; do [ -f $R/STOP ] && exit 3; sleep 600; done
        if [ ! -f $wd2/iter_$IT2.pth ]; then
            g=$(acquire 32); genv $g; L "$a s$s 2 단계 학습 GPU$g ($ck1)"
            ( source scripts/common.sh; run_train $cfg2 $wd2 --seed $s --cfg-options load_from=$ck1 ) > $R/s2_${a}_s$s.log 2>&1 || { L "$a s$s 2 단계 실패"; exit 1; }
        fi
        CUDA_VISIBLE_DEVICES="" $PY tools/ema_to_ckpt.py $wd2 $IT2 --config $te >> $R/s2_${a}_s$s.log 2>&1 || { L "$a s$s EMA 실패"; exit 1; }
    fi
    # 2 단계 평가(정보)
    if [ $a = B ] && [ -f $MG/eval_s2_B_s$s/summary.json ]; then mkdir -p $R/eval_s2_B_s$s; cp -n $MG/eval_s2_B_s$s/summary.json $R/eval_s2_B_s$s/; fi
    mkdir -p $R/eval_s2_${a}_s$s; held_eval $te $ck2 $R/eval_s2_${a}_s$s || exit 1
    # 525 장면 train 덤프 → MCMC 정답
    dump=$R/dump_${a}_s$s; tgt=$R/mcmc_${a}_s$s
    if [ ! -f $tgt/targets_mcmc.npz ]; then
        if [ ! -f $dump/manifest.json ] || [ ! -f $dump/DONE ]; then
            g=$(acquire 30); genv $g; L "$a s$s train 덤프 GPU$g"
            $PY tools/plan_scorer/dump_plan_feats.py $te $ck2 --split train --out $dump --workers 8 \
                --cfg-options data.train.ann_file=$FIT > $R/dump_${a}_s$s.log 2>&1 || { L "$a s$s 덤프 실패"; exit 1; }
            touch $dump/DONE
        fi
        CUDA_VISIBLE_DEVICES="" $PY tools/mcmc_sft/gen_mcmc_targets.py --dump $dump --info $FIT --out $tgt \
            --eps 0.5 --n_steps 10 --seed 20261105 --workers 24 --proposal smooth --corr_len_s 1.0 --speed_bins 0.5,3,6,9 \
            --no_reverse_m 0.05 > $R/gen_${a}_s$s.log 2>&1 || { L "$a s$s 정답 생성 실패"; exit 1; }
    fi
    # MCMC SFT
    wd3=$R/train_sft_${a}_s$s; ck3=$wd3/iter_${IT3}_ema.pth
    if [ ! -f $ck3 ]; then
        if [ ! -f $wd3/iter_$IT3.pth ]; then
            g=$(acquire 32); genv $g; L "$a s$s MCMC SFT GPU$g"
            ( source scripts/common.sh; run_train $C/sft_$a.py $wd3 --seed $s --cfg-options load_from=$ck2 data.train.plan_sft_target_file=$tgt/targets_mcmc.npz ) \
                > $R/sft_${a}_s$s.log 2>&1 || { L "$a s$s SFT 실패"; exit 1; }
        fi
        CUDA_VISIBLE_DEVICES="" $PY tools/ema_to_ckpt.py $wd3 $IT3 --config $C/sft_$a.py >> $R/sft_${a}_s$s.log 2>&1 || { L "$a s$s SFT EMA 실패"; exit 1; }
    fi
    mkdir -p $R/eval_sft_${a}_s$s; held_eval $te $ck3 $R/eval_sft_${a}_s$s || exit 1
    L "$a s$s 완료: L2 $(python3 -c "import json;d=json.load(open('$R/eval_sft_${a}_s$s/summary.json'));print(round(d['L2_avg'],4), round(d['col_avg'],5))")"
}

L "시작 pid $$ (사전 등록 $(cut -c1-12 $R/prereg.sha256 | head -1))"
PIDS=()
for j in B:2 B:0 B:1 RP:0 RP:1 RP:2; do
    ( pipe ${j%%:*} ${j##*:} ) & PIDS+=($!); sleep 5
done
rc=0; for p in "${PIDS[@]}"; do wait $p || rc=1; done
[ $rc = 0 ] || { L "일부 실패 → 판정 안 함"; exit 1; }
python3 tools/c2_r/decide_rp.py >> $LOG 2>&1; L "C2-RP 판정 끝 → $R/verdict_rp.json"
