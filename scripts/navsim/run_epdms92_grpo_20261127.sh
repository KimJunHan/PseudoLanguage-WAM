#!/bin/bash
# 신규(2026-11-27): NAVSIM EPDMS ≥ 92 선택지 (3) "EPDMS 정렬 보상 GRPO 3 시드 + 점수 머리/판정기 재적합" — GPU2 체인(사용자 승인 11-27 "진행하자").
#   문서 docs/navsim_epdms92_20261127.md §7(사전 등록). config configs/navsim/v2_teacher/grpo_epdms_20261127/full_s{0,1,2}.py
#   (= 현재 최종 grpo_safe_20261116 과 같은 기반·시드, 보상 가중만 공식 EPDMS (5,5,2,2,2)+두 프레임 EC; workers 4).
#   GPU 규칙(main 지시 11-27):
#     - GPU2 는 B2D fold A 가 **완전히** 끝난 뒤에만: fold A 실행기 PID 4071116 없음 + 교사 서버 PGID 4071239 프로세스 없음
#       + GPU2 에 compute 프로세스 없음(fold A CARLA 포함) + CarlaUE4 -graphicsadapter=2 프로세스 없음. 10 분 간격 확인.
#     - GPU1(fold B CARLA)·GPU0·GPU3 사용 안 함. CARLA 실행 안 함. CUDA_VISIBLE_DEVICES=2 고정.
#   단계(각 단계 끝 표식 — 재실행하면 끝난 단계 건너뜀, 실패 시 그 자리에서 멈춤(건너뛰기·무시 없음)):
#     0) CPU 시험(run_cpu_tests_vz0_b32_20261112 + test_safe_reward_cfg_20261116) → GPU2 스모크 2 step(full_s0 config, --smoke) + 엄격 적재
#     1) GRPO 3 시드 동시(GPU2, 각 ≈ 10 GB, 채점 워커 6). 시그널 종료(rc ≥ 128)만 latest.pth 에서 재개(최대 2 회, 기존 체인과 같은 규칙).
#     2) navtrain 덤프(결정적 평가 경로, 예측 지도 포함): 안전 헤드 창 4 개(시드 2 체인과 같은 경계) + 사슬 창 chains_ext 45,210(2 샤드)
#        — 시드당 6 작업, 동시 6, 각 --max-gpu-gb 4.
#     3) CPU 라벨 채점: score_modes(안전 헤드 창) · score_chain_states(사슬 창), navtrain 지표 캐시만.
#   그 뒤(헤드 학습·규칙 A·EC 벌점·교체 판정기 재적합 → held 1 회 → 검토 2 회 → navtest·navhard)는 문서 §7 사전 등록대로 별도 실행.
#   navtest·navhard 는 이 체인에서 추론·채점하지 않는다.
#   중지: touch results/navsim_epdms92_20261127/grpo/STOP (60 초 안에 작업 그룹 종료).
set -u
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 PYTHONPATH=. OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
unset HIPAD_ALLOW_GPU0 GRPO_ALLOW_GPU HEADROOM_ALLOW_GPU HIPAD_DAF_DETERMINISTIC
O=results/navsim_epdms92_20261127/grpo
mkdir -p $O
GC=configs/navsim/v2_teacher/grpo_epdms_20261127
MCFG=configs/navsim/v2_teacher/stage2/mcmc_sft_vz0_b32/sft_mcmc.py
TCFG=configs/navsim/v2_teacher/stage2/test_e3_nuim_gtfilt_vz0_b32.py
OLD=results/grpo_navsim_vz0_b32_20261112
GATES=$OLD/gates
INIT=$(python -c "import json;print(json.load(open('$OLD/select/selection.json'))['init'])")
HO=results/navsim_headroom_20261116/tokens_5000.npz
CH=results/navsim_epdms90_20261123/chains_ext.npz
G=tools/navsim/grpo
SCORE_WORKERS=6
FOLDA_PID=4071116; FOLDA_SRV_PGID=4071239
BUS2=$(nvidia-smi -i 2 --query-gpu=pci.bus_id --format=csv,noheader | head -1)
log() { echo "[$(date '+%F %T')] $*" | tee -a $O/run.log; }
PGS=""
kill_all() { for g in $PGS; do kill -TERM -- -$g 2>/dev/null; done; sleep 10; for g in $PGS; do kill -KILL -- -$g 2>/dev/null; done; }
guard() { [ -f $O/STOP ] && { log "STOP 파일 → 중지"; kill_all; echo GRPO92_STOPPED >> $O/run.log; exit 3; }; return 0; }
gpu2_busy() {  # fold A 흔적 또는 GPU2 의 남의 compute 프로세스가 있으면 0(바쁨)
  kill -0 $FOLDA_PID 2>/dev/null && { echo "fold A 실행기 PID $FOLDA_PID"; return 0; }
  [ -n "$(ps -eo pgid= | awk -v g=$FOLDA_SRV_PGID '$1==g')" ] && { echo "교사 서버 그룹 $FOLDA_SRV_PGID"; return 0; }
  pgrep -f "CarlaUE4.*graphicsadapter=2" >/dev/null && { echo "CARLA(GPU2)"; return 0; }
  local n; n=$(nvidia-smi --query-compute-apps=pid,gpu_bus_id --format=csv,noheader 2>/dev/null | awk -F', ' -v b="$BUS2" '$2==b' | wc -l)
  [ "$n" -gt 0 ] && { echo "GPU2 compute 프로세스 $n 개"; return 0; }
  return 1
}
# GPU2 를 이 체인 아닌 프로세스가 쓰기 시작하면(예: fold A 재개) 알림만 남김 — 우리 작업은 fold A 종료 뒤에만 시작하므로 정상 상황에서는 없음
run_jobs() {  # 동시 $1 개, 나머지 인자 "이름|표식파일|명령". 실패 하나면 남은 그룹 정리 후 1.
  local slots=$1; shift
  local -a Q=("$@"); local -A P=(); local rc=0 i=0 name mark cmd pid rest
  while [ $i -lt ${#Q[@]} ] || [ ${#P[@]} -gt 0 ]; do
    guard
    while [ $i -lt ${#Q[@]} ] && [ ${#P[@]} -lt $slots ]; do
      name=${Q[$i]%%|*}; rest=${Q[$i]#*|}; mark=${rest%%|*}; cmd=${rest#*|}; i=$((i + 1))
      if [ -f "$mark" ]; then log "$name 이미 끝남($mark)"; continue; fi
      setsid bash -c "$cmd" >> $O/$name.log 2>&1 < /dev/null &
      pid=$!; P[$pid]="$name|$mark"; PGS="$PGS $pid"; log "$name 시작(PGID $pid)"
    done
    sleep 60
    for pid in "${!P[@]}"; do
      if ! kill -0 $pid 2>/dev/null; then
        wait $pid; local r=$?; name=${P[$pid]%%|*}; mark=${P[$pid]#*|}; unset "P[$pid]"
        if [ $r = 0 ] && [ -f "$mark" ]; then log "$name 끝"; else log "$name 실패 rc=$r(표식 $mark) → 중지"; rc=1; fi
      fi
    done
    if [ $rc != 0 ]; then kill_all; return 1; fi
  done
  return 0
}
log "=== EPDMS 정렬 GRPO 체인 시작 (INIT $INIT, GPU2 bus $BUS2) ==="
[ -f "$INIT" ] || { log "INIT 없음"; exit 1; }
# ---------------------------------------------------------------- 대기: fold A 완전 종료
while :; do
  guard
  why=$(gpu2_busy) || break
  log "대기: GPU2 사용 중($why) → 600 초 뒤"; sleep 600
done
log "GPU2 비었음(fold A 실행기·교사 서버·CARLA·compute 없음) → 시작"
export GRPO_ALLOW_GPU2_EPDMS92=1 EPDMS92_ALLOW_GPU2=1
# ---------------------------------------------------------------- 0) CPU 시험 + 스모크
if [ ! -f $O/.smoke_ok ]; then
  GRPO_TEST_CKPT="$INIT" GRPO_TEST_CFG="$MCFG" CUDA_VISIBLE_DEVICES="" python $G/tests/run_cpu_tests_vz0_b32_20261112.py > $O/cputest.log 2>&1 \
    || { log "CPU 단위 시험 실패($O/cputest.log)"; exit 1; }
  CUDA_VISIBLE_DEVICES="" python $G/tests/test_safe_reward_cfg_20261116.py >> $O/cputest.log 2>&1 || { log "보상 가중 config 시험 실패"; exit 1; }
  SM=$O/smoke; rm -rf $SM/wd
  timeout 900 python $G/train_loop.py $GC/full_s0.py --model-config $MCFG --init-ckpt "$INIT" --work-dir $SM/wd --gates-dir $GATES \
    --smoke --max-steps 2 --score-workers $SCORE_WORKERS --no-resume > $O/smoke.log 2>&1 || { log "스모크 GRPO 실패($O/smoke.log)"; exit 1; }
  CUDA_VISIBLE_DEVICES="" python $G/check_load.py --config $TCFG --ckpt $SM/wd/final_ema.pth > $O/smoke_check_load.log 2>&1 || { log "스모크 ckpt 엄격 적재 실패"; exit 1; }
  log "스모크 통과: $(tail -n 1 $SM/wd/log.jsonl | cut -c1-200)"
  touch $O/.smoke_ok
fi
# ---------------------------------------------------------------- 1) GRPO 3 시드
train_cmd() {  # 시드 → 재개 포함 학습 명령(시그널 종료만 2 회까지 재개)
  local s=$1 wd=$O/runs/full_s$1
  echo "mkdir -p $wd; try=0; while :; do python $G/train_loop.py $GC/full_s$s.py --model-config $MCFG --init-ckpt $INIT --work-dir $wd \
--gates-dir $GATES --score-workers $SCORE_WORKERS; rc=\$?; [ \$rc = 0 ] && exit 0; [ \$rc = 3 ] && { touch $wd/G3_STOPPED_RC3; exit 0; }; \
[ \$rc -ge 128 ] && [ \$try -lt 2 ] || exit \$rc; try=\$((try+1)); echo \"[재개] rc=\$rc try \$try\"; sleep 60; done"
}
J=()
for s in 0 1 2; do J+=("train_s$s|$O/runs/full_s$s/final_ema.pth|$(train_cmd $s)"); done
run_jobs 3 "${J[@]}" || { echo GRPO92_TRAIN_FAILED >> $O/run.log; exit 1; }
for s in 0 1 2; do CUDA_VISIBLE_DEVICES="" python $G/check_load.py --config $TCFG --ckpt $O/runs/full_s$s/final_ema.pth > $O/check_load_s$s.log 2>&1 \
  || { log "full_s$s 엄격 적재 실패"; exit 1; }; done
echo GRPO92_TRAIN_DONE >> $O/run.log
# ---------------------------------------------------------------- 2) navtrain 덤프(GPU2, 결정적, 지도 포함)
export HIPAD_DAF_DETERMINISTIC=1
NALL=$(python -c "import numpy as np;print(len(np.load('$CH')['split']))"); H=$((NALL / 2))
J=()
for s in 0 1 2; do
  ck=$O/runs/full_s$s/final_ema.pth; d=$O/dump/s$s
  for w in "heldout_0_5000 0 5000" "train_5000_11667 5000 6667" "train_11667_23334 11667 11667" "train_23334_35000 23334 11666"; do
    set -- $w
    J+=("dump_s${s}_$1|$d/$1/DONE|python tools/navsim/epdms92/dump_eval_features_map.py $TCFG $ck --heldout-tokens $HO --workers 4 --max-gpu-gb 4 --out $d/$1 --start $2 --count $3")
  done
  J+=("dump_s${s}_chain_a|$d/chain_a/DONE|python tools/navsim/epdms92/dump_chain_windows_map.py $TCFG $ck --chains $CH --out $d/chain_a --start 0 --count $H --workers 4 --max-gpu-gb 4")
  J+=("dump_s${s}_chain_b|$d/chain_b/DONE|python tools/navsim/epdms92/dump_chain_windows_map.py $TCFG $ck --chains $CH --out $d/chain_b --start $H --count $((NALL - H)) --workers 4 --max-gpu-gb 4")
done
run_jobs 6 "${J[@]}" || { echo GRPO92_DUMP_FAILED >> $O/run.log; exit 1; }
echo GRPO92_DUMP_DONE >> $O/run.log
# ---------------------------------------------------------------- 3) CPU 라벨 채점(navtrain 지표 캐시)
J=()
for s in 0 1 2; do
  d=$O/dump/s$s
  for n in heldout_0_5000 train_5000_11667 train_11667_23334 train_23334_35000; do
    J+=("score_s${s}_$n|$d/$n/score/scores.npz|source scripts/navsim/navsim_env.sh >/dev/null 2>&1; \$NAVSIM_PY tools/navsim/headroom/score_modes.py --modes $d/$n/modes.npz --out $d/$n/score --workers 6")
  done
  for n in chain_a chain_b; do
    J+=("score_s${s}_$n|$d/$n/score/scores.npz|source scripts/navsim/navsim_env.sh >/dev/null 2>&1; \$NAVSIM_PY tools/navsim/ec_consistency/score_chain_states.py --modes $d/$n/modes.npz --out $d/$n/score --workers 6")
  done
done
CUDA_VISIBLE_DEVICES="" run_jobs 4 "${J[@]}" || { echo GRPO92_SCORE_FAILED >> $O/run.log; exit 1; }
echo GRPO92_ALL_DONE >> $O/run.log
log "=== GPU·채점 단계 끝 — 다음: 문서 §7 사전 등록대로 헤드·판정기 재적합(CPU) → held 1 회 ==="
