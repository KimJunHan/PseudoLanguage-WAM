#!/usr/bin/env bash
# 보류: 사용자 12-03 — 모델 최종 확정 뒤 맨 마지막에 측정 (docs/latency/teacher_final_20261203.md)
# 수정(2026-12-03): 최종 교사 답 생성 지연 재측정 대기기 — 새 파일(run_navsim_idle_20261105.sh 의 측정 규약 그대로).
#   사용자 12-03 "최종 교사로 다시 측정하자". 측정 = NAVSIM(navsim_merged_foldA_qa)·nuScenes(merged_foldA_qa) 각각
#   hf_ref(HF generate + 문법 + 2 차 순전파, --save_ref) → n2_lm_last(GPU 문법 + CUDA graph, 토큰을 hf_ref 와 대조).
#   배치 1, bf16, 같은 32 표본(예열 2 + 측정 30).
#   GPU 선택: GPU 0·2·3 중 남의 연산 프로세스 0 개가 20 초 간격 3 회 연속이면 그 GPU 에서 실행(GPU1 은 B2D CARLA 전용 — 절대 안 씀,
#   GPU0 은 HIPAD_ALLOW_GPU0=1). 측정 중 2 초마다 GPU 프로세스·/proc/loadavg 기록, 남의 프로세스가 보이면 그 설정을 다시 잰다.
#   2026-12-05 00:00 KST 까지 유휴 GPU 가 없으면 남의 프로세스가 가장 적은 GPU(여유 ≥ 30 GB)에서 재고 'shared' 로 기록한다.
#   남의 작업은 죽이거나 멈추지 않는다. 실행은 사본으로(원본 편집 금지 규칙).
set -uo pipefail
REPO=/home1/irteam/data-vol1/src/HiP-AD_refactor
cd "$REPO"
source /home1/irteam/data-vol1/hipad_env.sh
B=/home1/irteam/data-vol1/anaconda3/envs/hipad_bw/bin
export CC=$B/x86_64-conda-linux-gnu-cc CXX=$B/x86_64-conda-linux-gnu-g++
export PYTHONPATH=. CUDA_DEVICE_ORDER=PCI_BUS_ID
export TORCHINDUCTOR_CACHE_DIR=$REPO/tools/latency/build/inductor_cache
export LAT_SCRATCH=${LAT_SCRATCH:?LAT_SCRATCH 필요(배치1 기준 은닉 저장 위치)}
SO=${SO:-results/latency/teacher_final_20261203}; LOG=$SO/logs; mkdir -p "$LOG" "$LAT_SCRATCH"
STATUS=$SO/status.tsv
[ -f "$STATUS" ] || printf "job\ttry\tgpu\tmode\trc\tcpid\tforeign\tstart\tend\tload1_mean\tload1_max\n" > "$STATUS"
DEADLINE=$(TZ=Asia/Seoul date -d '2026-12-05 00:00' +%s)
CANDS=(2 3 0)
ST_NAV=results/latency/navsim_idle_20261105/samples_navtest_A.json
TLN="python tools/latency/teacher_latency_navsim_final20261203.py --n 30 --warmup 2"
TLU="python tools/latency/teacher_latency_final20261203.py --n 30 --warmup 2"
N2="--engine fast --hidden inloop --decode graph_all --vision perimg_graph --prefill graph --prep threads --reuse_prev 1 --lm_head last"
declare -A J=(
  [nav_hf_ref]="$TLN --samples $ST_NAV --tag final_nav_hf_ref --engine hf --save_ref"
  [nav_n2_lm_last]="$TLN --samples $ST_NAV --tag final_nav_n2_lm_last $N2"
  [nus_hf_ref]="$TLU --tag final_nus_hf_ref --engine hf --save_ref"
  [nus_n2_lm_last]="$TLU --tag final_nus_n2_lm_last $N2"
)
ORDER=(nav_hf_ref nav_n2_lm_last nus_hf_ref nus_n2_lm_last)
[ $# -gt 0 ] && ORDER=("$@")

apps() { nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader -i "$1"; }
napps() { apps "$1" | grep -c . ; }
freemb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | tr -d ' '; }
log() { echo "[$(TZ=Asia/Seoul date '+%F %T')] $*" | tee -a "$SO/waiter.log"; }

find_idle() {   # 남의 연산 프로세스 0 이 3 회 연속(20 초 간격)인 첫 GPU
  for g in "${CANDS[@]}"; do
    [ "$g" = 1 ] && continue
    local ok=1
    for k in 1 2 3; do
      [ "$(napps "$g")" -eq 0 ] || { ok=0; break; }
      [ $k -lt 3 ] && sleep 20
    done
    [ $ok = 1 ] && { echo "$g"; return 0; }
  done
  return 1
}
fewest() {      # 마감 뒤: 남의 프로세스가 가장 적고 여유 ≥ 30 GB 인 GPU
  local best="" bn=999999 bf=0
  for g in "${CANDS[@]}"; do
    [ "$g" = 1 ] && continue
    local n f; n=$(napps "$g"); f=$(freemb "$g")
    [ "$f" -ge 30000 ] || continue
    if [ "$n" -lt "$bn" ] || { [ "$n" -eq "$bn" ] && [ "$f" -gt "$bf" ]; }; then best=$g; bn=$n; bf=$f; fi
  done
  [ -n "$best" ] && { echo "$best"; return 0; }
  return 1
}

log "대기기 시작 pid $$, 마감 $(TZ=Asia/Seoul date -d @$DEADLINE '+%F %T') KST, 순서 ${ORDER[*]}"
for t in "${ORDER[@]}"; do
  try=0
  while true; do
    now=$(date +%s)
    if [ "$now" -lt "$DEADLINE" ]; then
      g=$(find_idle) || { sleep 60; continue; }
      mode=idle
    else
      g=$(fewest) || { log "$t: 마감 뒤 여유 30 GB GPU 없음 → 60 초 뒤 다시"; sleep 60; continue; }
      mode=shared
    fi
    exec 9>"/tmp/claude-500/gpu${g}_timing.lock"
    flock -n 9 || { exec 9>&-; sleep 30; continue; }
    if [ "$mode" = idle ] && [ "$(napps "$g")" -ne 0 ]; then flock -u 9; exec 9>&-; continue; fi
    try=$((try + 1))
    P="$LOG/$t.try$try"
    { echo "# $t try $try gpu $g mode $mode $(TZ=Asia/Seoul date '+%F %T') before:"; apps "$g"; echo "# loadavg $(cat /proc/loadavg)";
      echo "# nvidia-smi all:"; nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader; } > "$P.procs"
    EXTRA=""; [ "$g" = 0 ] && EXTRA="HIPAD_ALLOW_GPU0=1"
    t0=$(TZ=Asia/Seoul date '+%F %T')
    log "$t try $try → GPU$g ($mode)"
    # shellcheck disable=SC2086
    env CUDA_VISIBLE_DEVICES=$g $EXTRA ${J[$t]} > "$P.log" 2>&1 &
    CPID=$!
    : > "$P.during"; : > "$P.load"
    while kill -0 $CPID 2>/dev/null; do
      ts=$(date +%T); apps "$g" | sed "s/^/$ts /" >> "$P.during"; echo "$ts $(cat /proc/loadavg)" >> "$P.load"; sleep 2
    done
    wait $CPID; rc=$?
    { echo "# after (rc=$rc) $(TZ=Asia/Seoul date '+%F %T'):"; apps "$g"; echo "# loadavg $(cat /proc/loadavg)"; } >> "$P.procs"
    flock -u 9; exec 9>&-
    t1=$(TZ=Asia/Seoul date '+%F %T')
    foreign=$(awk '{print $2}' "$P.during" | tr -d ',' | sort -u | grep -v -x "$CPID" | grep -v '^$' | tr '\n' ' ' || true)
    lstat=$(awk '{s+=$2; if($2>m)m=$2; n++} END{if(n) printf "%.1f\t%.1f", s/n, m; else printf "nan\tnan"}' "$P.load")
    printf "%s\t%s\t%s\t%s\t%s\t%s\t[%s]\t%s\t%s\t%s\n" "$t" "$try" "$g" "$mode" "$rc" "$CPID" "$foreign" "$t0" "$t1" "$lstat" >> "$STATUS"
    log "$t try $try rc=$rc gpu=$g mode=$mode foreign=[$foreign] load(mean,max)=$lstat"
    grep -E "^\[(summary|equiv|hid_vs_ref|per_folder_ms|capture)" "$P.log" | tail -5 | tee -a "$SO/waiter.log"
    if [ $rc -ne 0 ]; then log "!! $t 실패(rc=$rc) — 대기기 중단, 원인 확인 필요($P.log)"; exit 1; fi
    js="$SO/teacher_latency_final_${t}.json"
    cp "$js" "$P.json" 2>/dev/null || true
    if [ "$mode" = idle ] && [ -n "${foreign// /}" ]; then
      log "!! $t: 측정 중 남의 프로세스 [$foreign] → 유휴 GPU 에서 다시 잰다"; continue
    fi
    echo "$t try$try gpu$g $mode" > "$LOG/$t.FINAL"
    break
  done
done
log "DONE"; echo DONE > "$SO/DONE"
