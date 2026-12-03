#!/bin/bash
# 신규(2026-12-03): C2-SG held 선별 — 4 군(T/S/O/NG) × 학생 시드 0/1/2 = 12 실행 → decide.py 1 회.
#   사전 등록 docs/c2_student_gaussian_prereg_20261203.md (해시 results/c2_sg_20261203/prereg.sha256). 실행은 사본(*.run_<시각>.sh)으로.
#   GPU 2/3/0 중 여유(− 우리 체인 최근 20 분 예약) ≥ NEED+MARGIN 인 곳, 동시 ≤ MAXJ. GPU1 은 쓰지 않는다. STOP 파일이면 새 작업 안 띄움.
cd /home1/irteam/data-vol1/src/HiP-AD_refactor || exit 1
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1
R=results/c2_sg_20261203; LOG=$R/run.log
NEED=18; MARGIN=8; MAXJ=2
exec 9>$R/.lock; flock -n 9 || { echo "이미 실행 중"; exit 1; }
L() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $LOG; }
free_gb() { nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits -i $1 | awk -F, '{printf "%d", ($1-$2)/1024}'; }
reserved_gb() {
    python3 - "$1" <<'PYEOF'
import re, sys, time, datetime
g = sys.argv[1]; now = time.time(); tot = 0
for f, need in (("results/c2_ls_20261203/run.log", 40), ("results/c2_temporal_20261203/oracle/run.log", 26),
                ("results/c2_temporal_20261203/run.log", 26), ("results/c2_sg_20261203/run.log", 18)):
    try:
        lines = open(f).read().splitlines()
    except FileNotFoundError:
        continue
    for ln in lines:
        m = re.match(r"\[(\d\d)-(\d\d) (\d\d:\d\d:\d\d)\] .* GPU(\d)$", ln)
        if not m or m.group(4) != g:
            continue
        t = datetime.datetime.strptime(f"2026-{m.group(1)}-{m.group(2)} {m.group(3)}", "%Y-%m-%d %H:%M:%S").timestamp()
        if now - t < 600:
            tot += need
print(tot)
PYEOF
}
pick_gpu() { for g in 2 3 0; do local f r; f=$(free_gb $g); r=$(reserved_gb $g); [ $(( f - r )) -ge $(( NEED + MARGIN )) ] && { echo $g; return; }; done; }
stop() { [ -f $R/STOP ] && { L "STOP → 새 작업 시작 안 함, 종료"; exit 3; }; }
L "시작 pid $$ (사전 등록 $(head -c 12 $R/prereg.sha256))"
PIDS=()
for s in 0 1 2; do
  for a in T O S NG; do
    [ -f $R/${a}_s${s}/held.npz ] && { L "$a s$s 있음"; continue; }
    while :; do
        stop
        NP=(); for p in "${PIDS[@]}"; do kill -0 $p 2>/dev/null && NP+=($p); done; PIDS=("${NP[@]}")
        if [ ${#PIDS[@]} -lt $MAXJ ]; then g=$(pick_gpu); [ -n "$g" ] && break; fi
        sleep 60
    done
    mkdir -p $R/${a}_s${s}
    if [ "$g" = 0 ]; then E="HIPAD_ALLOW_GPU0=1 CUDA_VISIBLE_DEVICES=0"; else E="CUDA_VISIBLE_DEVICES=$g"; fi
    env $E python tools/c2_sg/sg.py --arm $a --seed $s > $R/${a}_s${s}/train.log 2>&1 &
    PIDS+=($!)
    L "$a s$s GPU$g"
    sleep 90
  done
done
for p in "${PIDS[@]}"; do wait $p; done
for s in 0 1 2; do for a in T O S NG; do
    [ -f $R/${a}_s${s}/held.npz ] || { L "실패: $a s$s held.npz 없음 (로그 $R/${a}_s${s}/train.log)"; exit 2; }
done; done
python tools/c2_sg/decide.py >> $LOG 2>&1 && L "판정 끝" || L "실패: decide"
