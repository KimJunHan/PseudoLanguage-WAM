#!/bin/bash
# 신규(2026-12-02): 행동 머리 NAVSIM — navtrain 남은 창 57,834 × 배포 GRPO 3 시드 기록(기존 agentdump 45,210 창과 합쳐 navtrain 전수 103,044).
#   도구 tools/nusc_action_head/dump_navtrain_rest.py(dump_chain_windows_agent 사본, 스모크 4 창 기존 agentdump 와 21 키 비트 동일).
#   시드마다 4 조각, 전부 GPU3(GPU0 은 CARLA 그래픽 문맥 있음). 실행은 사본으로. STOP 파일이면 모든 조각 종료. 실패 시 멈춤(재시도·건너뛰기 없음, 끝난 덩어리는 이어짐).
set -u
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1
export HIPAD_DAF_DETERMINISTIC=1 PYTHONPATH=. OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
W=results/navsim_action_head_20261202/navtrain_dump; LOG=$W/run.log
exec 9>"$W/.run.lock"; flock -n 9 || { echo "이미 실행 중"; exit 1; }
CFG=configs/navsim/v2_teacher/stage2/test_e3_nuim_gtfilt_vz0_b32.py
CH=$W/chains_rest.npz; N=57834; NSH=4; PER=$(( (N + NSH - 1) / NSH ))
log() { echo "[$(date '+%F %T')] $*" | tee -a $LOG; }
gpu_ok() { local f c; f=$(nvidia-smi -i $1 --query-gpu=memory.free --format=csv,noheader,nounits | head -1); c=$(nvidia-smi -i $1 | grep -c CarlaUE4); [ "$f" -ge 20480 ] && [ "$c" = 0 ]; }
PGS=""
kill_all() { for g in $PGS; do kill -TERM -- -$g 2>/dev/null; done; sleep 10; for g in $PGS; do kill -KILL -- -$g 2>/dev/null; done; }
declare -A P=()
k=0
for s in 0 1 2; do for j in $(seq 0 $((NSH - 1))); do
  name=s${s}_r$j; st=$((j * PER)); cnt=$(( N - st < PER ? N - st : PER ))
  [ -f $W/$name/DONE ] && { log "$name 이미 끝남"; continue; }
  g=3; k=$((k + 1))   # GPU0 에는 B2D CARLA(GPU1) 의 Vulkan 그래픽 문맥이 있어 쓰지 않음 → 전부 GPU3
  until gpu_ok $g; do [ -f $W/STOP ] && { log STOP; kill_all; exit 3; }; log "GPU$g 여유 < 20 GB 또는 CarlaUE4 → 5 분 뒤"; sleep 300; done
  if [ $g = 0 ]; then ENVG="CUDA_VISIBLE_DEVICES=0 HIPAD_ALLOW_GPU0=1"; else ENVG="CUDA_VISIBLE_DEVICES=3 HEADROOM_ALLOW_GPU=3"; fi
  setsid bash -c "env $ENVG python tools/nusc_action_head/dump_navtrain_rest.py $CFG results/grpo_navsim_safe_20261116/runs/full_s$s/final_ema.pth --chains $CH --out $W/$name --start $st --count $cnt --workers 3 --max-gpu-gb 3" >> $W/$name.log 2>&1 < /dev/null &
  pid=$!; P[$pid]=$name; PGS="$PGS $pid"; log "$name 시작 GPU$g [$st,+$cnt) PGID $pid"; sleep 20
done; done
rc=0
while [ ${#P[@]} -gt 0 ]; do
  [ -f $W/STOP ] && { log "STOP → 모든 조각 종료"; kill_all; exit 3; }
  sleep 60
  for pid in "${!P[@]}"; do
    if ! kill -0 $pid 2>/dev/null; then wait $pid; r=$?; name=${P[$pid]}; unset "P[$pid]"
      if [ $r = 0 ] && [ -f $W/$name/DONE ]; then log "$name 끝"; else log "$name 실패 rc=$r → 전체 중지"; kill_all; exit 6; fi
    fi
  done
done
log "NAVTRAIN_REST_DUMP_DONE"
