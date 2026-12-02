#!/bin/bash
# 수정(2026-12-02 20시): B2D NAVSIM 레시피 GRPO 시드 병렬 대기기(조정자 승인: 빈 GPU 채우기 상시 지시) — 새 파일.
#   같은 사전 등록(docs/b2d_grpo_navsimrecipe_20261202.md)·같은 관문(results/b2d_grpo_nr_20261202/gates, 읽기만)·같은 config.
#   시드마다 GPU 2·3·0(0 은 HIPAD_ALLOW_GPU0=1) 중 먼저 "사용 + NEED ≤ CAP" 인 곳에 띄운다. GPU1 금지.
#   결과 폴더는 따로(RD2 = results/b2d_grpo_nr_20261202_par/runs/s<N>), 잠금·STOP 도 따로($RD2/.chain.lock, $RD2/STOP).
#   직렬 체인(results/b2d_grpo_nr_20261202/run.*.sh)은 $RD/STOP 으로 s0 뒤 s1·s2 를 띄우지 않고 멈춘다(실행 중 스크립트 무수정).
#   그 대가로 s0 의 시그널 재시도는 이 대기기가 맡는다(SUPERVISE_S0=1: s0 프로세스가 DONE·G3_STOP 없이 끝나면 같은 work_dir 에서 재개).
#   재시도: 종료 코드 ≥ 128(시그널)만, 시드당 MAX_RETRY 번. 0·3(G3) = 끝. 그 밖 = 그 시드 정지(기록).
source /home1/irteam/data-vol1/hipad_env.sh || { echo "hipad_env.sh source 실패"; exit 1; }
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source scripts/common.sh
set -u
unset HIPAD_DAF_DETERMINISTIC
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=8 OPENBLAS_CORETYPE=SkylakeX PYTHONPATH=.
SEEDS=${SEEDS:-"1 2"}
GPUS=${GPUS:-"2 3 0"}
CAP_MIB=${CAP_MIB:-115000}
NEED_MIB=${NEED_MIB:-32000}
MAX_RETRY=${MAX_RETRY:-2}
SUPERVISE_S0=${SUPERVISE_S0:-1}
S0_WD=${S0_WD:-results/b2d_grpo_nr_20261202/runs/s0}   # 수정(12-03): 감독할 s0 폴더(병렬 폴더의 s0 를 감독하려면 지정)
MCFG=configs/b2d/v2_teacher/stage2/mcmc_sft/sft_mcmc.py
INIT=results/hipad_b2d_laq_v2_teacher_stage3_sft_mcmc_s0/iter_35212_ema.pth
GC=configs/b2d/v2_teacher/grpo_nr_20261202
TL=tools/b2d/grpo_nr/train_loop_nr.py
RD=results/b2d_grpo_nr_20261202
GATES=$RD/gates
RD2=results/b2d_grpo_nr_20261202_par
mkdir -p "$RD2/runs"
exec 7>"$RD2/.chain.lock"; flock -n 7 || die "대기기가 이미 실행 중($RD2/.chain.lock)"
for g in $GPUS; do [ "$g" != 1 ] || die "GPU1 금지"; done
for f in "$GATES/g1.json" "$GATES/sigma_ref.json" "$GATES/g0_kernel.json" "$GATES/b0_stats.json" "$GATES/mu_ref.npz"; do [ -f "$f" ] || die "관문 산출물 없음: $f"; done
log "=== 병렬 대기기 SEEDS=\"$SEEDS\" GPUS=\"$GPUS\" NEED ${NEED_MIB} CAP ${CAP_MIB} s0 감독 $SUPERVISE_S0 ==="

declare -A WD PID TRY STATE GPUOF
for s in $SEEDS; do WD[$s]=$RD2/runs/s$s; TRY[$s]=0; STATE[$s]=pending; done
if [ "$SUPERVISE_S0" = 1 ]; then WD[0]=$S0_WD; TRY[0]=0; STATE[0]=external; SEEDS="0 $SEEDS"; fi

finished() { [ -f "${WD[$1]}/DONE" ] || [ -f "${WD[$1]}/G3_STOP.json" ]; }
pick_gpu() {
    local g used
    for g in $GPUS; do
        # 수정(12-03): GPU0 은 CARLA 가 그 GPU 에 없을 때만(학습이 있으면 CARLA 렌더링 VK_ERROR_DEVICE_LOST — 반대도 피함)
        if [ "$g" = 0 ] && nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader | xargs -r -I{} ps -o comm= -p {} | grep -qi carla; then continue; fi
        used=$(nvidia-smi -i "$g" --query-gpu=memory.used --format=csv,noheader,nounits) || continue
        if [ $((used + NEED_MIB)) -le "$CAP_MIB" ]; then echo "$g"; return 0; fi
    done
    return 1
}
launch() {   # $1 시드 $2 GPU
    local s=$1 g=$2 lg
    mkdir -p "${WD[$s]}"
    lg="${WD[$s]}/train_try${TRY[$s]}_$(date +%m%d_%H%M%S)_gpu$g.log"
    rm -f "${WD[$s]}/.rc"
    local extra=(); [ "$g" = 0 ] && extra=(HIPAD_ALLOW_GPU0=1)
    setsid env "${extra[@]}" CUDA_VISIBLE_DEVICES=$g B2D_NR_GPU=$g bash -c '"$@"; echo $? > "'"${WD[$s]}"'/.rc"' _ \
        $PY $TL $GC/full_s$s.py --model-config "$MCFG" --init-ckpt "$INIT" --work-dir "${WD[$s]}" --gates-dir "$GATES" \
        > "$lg" 2>&1 < /dev/null 7>&- 6>&- &   # 수정(12-03): 기동 잠금(fd 6)을 자식이 물려받아 다음 기동이 영영 막히던 결함
    PID[$s]=$!; GPUOF[$s]=$g; STATE[$s]=running
    log "s$s 기동 GPU$g try ${TRY[$s]} pid ${PID[$s]} → $lg"
    echo "$(date '+%F %T') s$s GPU$g try ${TRY[$s]} $lg" >> "$RD2/launches.txt"
}

while : ; do
    [ -e "$RD2/STOP" ] && { log "STOP — 새 기동 없이 종료(진행 중 학습은 그대로)"; exit 0; }
    alldone=1
    for s in $SEEDS; do
        case "${STATE[$s]}" in
          external)   # s0: 직렬 체인이 띄운 프로세스 감독
            if pgrep -f -- "--work-dir ${WD[$s]}( |$)" > /dev/null; then alldone=0
            elif finished "$s"; then STATE[$s]=done; log "s$s 끝(외부)"
            else
                TRY[$s]=$((TRY[$s] + 1))
                if [ "${TRY[$s]}" -gt "$MAX_RETRY" ]; then STATE[$s]=failed; log "s$s 재시도 초과"
                else STATE[$s]=pending; alldone=0; log "s$s 프로세스가 DONE 없이 끝남 → latest.pth 에서 재개 대기"; fi
            fi ;;
          running)
            alldone=0
            if [ -f "${WD[$s]}/.rc" ]; then
                rc=$(cat "${WD[$s]}/.rc")
                if [ "$rc" = 0 ] || [ "$rc" = 3 ]; then STATE[$s]=done; log "s$s 끝 rc=$rc (GPU${GPUOF[$s]})"
                elif [ "$rc" -ge 128 ]; then
                    TRY[$s]=$((TRY[$s] + 1))
                    if [ "${TRY[$s]}" -gt "$MAX_RETRY" ]; then STATE[$s]=failed; log "s$s 재시도 초과 rc=$rc"
                    else STATE[$s]=pending; log "s$s 시그널 종료 rc=$rc → 재개 대기"; fi
                else STATE[$s]=failed; log "s$s 실패 rc=$rc — 결정적 실패로 보고 이 시드 정지"; fi
            fi ;;
          pending)
            alldone=0
            if finished "$s"; then STATE[$s]=done; continue; fi
            exec 6>"results/.b2d_nr_par_launch2.lock"; flock 6   # 수정(12-03): 옛 잠금 파일은 실행 중 s0 가 fd 를 쥐고 있어 새 파일
            if g=$(pick_gpu); then launch "$s" "$g"; sleep 240 7>&- 6>&-; fi   # 메모리가 잡힐 때까지 다음 배치 보류
            exec 6>&- ;;
        esac
    done
    [ "$alldone" = 1 ] && { log "=== 모든 시드 끝: $(for s in $SEEDS; do printf 's%s=%s ' $s ${STATE[$s]}; done) ==="; exit 0; }
    sleep 120 7>&-
done
