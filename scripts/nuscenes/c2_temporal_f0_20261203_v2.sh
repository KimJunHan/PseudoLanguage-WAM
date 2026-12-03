#!/bin/bash
# 신규(2026-12-03): C2-T F0 관문 체인 v2 — 수정(15:4x): T s1 가 GPU3 에서 OOM(C2-LS 학습이 띄운 직후 메모리를 늘려 여유 측정이 낡음).
#   pick_gpu 가 우리 체인들(C2-LS·오라클·F0)의 최근 20 분 기동 기록을 예약으로 빼고 고른다(LS 40, 예측기 26 GiB). 그 밖은 v1 과 같다.
# (v1 머리말) C2-T F0 관문 체인 — docs/c2_map_prereg_20261203.md §3·§4.1(sha 10cace0e…). 실행은 사본(*.run_<시각>.sh)으로.
#   ① 특징 덤프 fit(525 장면)·held(175 장면) — GPU 1 장(가벼움) ② 쌍·렌더(CPU) ③ 예측기 T/NF/S/O × 시드 0/1/2 — 여유 메모리 있는 GPU(2, 3, 0[HIPAD_ALLOW_GPU0=1])에 동시 최대 3 개
#   ④ screen_f0.py 판정. GPU1 은 쓰지 않는다(B2D CARLA). 다른 작업은 건드리지 않는다. 실패는 그 자리에서 멈춘다(건너뛰기 없음). STOP 파일 = 새 작업 시작 안 함.
source /home1/irteam/data-vol1/hipad_env.sh || { echo "hipad_env.sh 실패"; exit 1; }
cd /home1/irteam/data-vol1/src/HiP-AD_refactor || exit 1
set -o pipefail
export CUDA_DEVICE_ORDER=PCI_BUS_ID
R=results/c2_temporal_20261203; FD=$R/feats; OUT=$R/f0
mkdir -p $FD $OUT
exec 7>"$R/.lock"; flock -n 7 || { echo "이미 실행 중"; exit 1; }
LOG=$R/run.log
L() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $LOG; }
NEED_DUMP=${NEED_DUMP:-12}; NEED_FP=${NEED_FP:-26}; MARGIN=${MARGIN:-16}   # GiB
free_gb() { nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits -i $1 | awk -F, '{printf "%d", ($1-$2)/1024}'; }
reserved_gb() {   # $1 = GPU — 최근 20 분 안에 우리 체인이 그 GPU 에 띄운 작업의 예약 합(GiB)
    python3 - "$1" <<'PYEOF'
import re, sys, time, datetime
g = sys.argv[1]; now = time.time(); tot = 0
for f, need in (("results/c2_ls_20261203/run.log", 40), ("results/c2_temporal_20261203/oracle/run.log", 26), ("results/c2_temporal_20261203/run.log", 26)):
    try:
        lines = open(f).read().splitlines()
    except FileNotFoundError:
        continue
    for ln in lines:
        m = re.match(r"\[(\d\d)-(\d\d) (\d\d:\d\d:\d\d)\] .* GPU(\d)$", ln)
        if not m or m.group(4) != g:
            continue
        t = datetime.datetime.strptime(f"2026-{m.group(1)}-{m.group(2)} {m.group(3)}", "%Y-%m-%d %H:%M:%S").timestamp()
        if now - t < 1200:
            tot += need
print(tot)
PYEOF
}
pick_gpu() {   # $1 = 필요 GiB → 여유(− 최근 예약)가 충분한 GPU 번호(2, 3, 0 순) 또는 빈 문자열
    for g in 2 3 0; do
        local f r; f=$(free_gb $g); r=$(reserved_gb $g)
        [ $(( f - r )) -ge $(( $1 + MARGIN )) ] && { echo $g; return; }
    done
}
envfor() { [ "$1" = 0 ] && echo "HIPAD_ALLOW_GPU0=1 CUDA_VISIBLE_DEVICES=0" || echo "CUDA_VISIBLE_DEVICES=$1"; }
stop() { [ -f $R/STOP ] && { L "STOP → 새 작업 시작 안 함, 종료"; exit 3; }; }
L "시작 pid $$ (사전 등록 $(cut -c1-12 $R/prereg.sha256))"
# ① 덤프
for sp in fit held; do
    [ -f $FD/${sp}_feat.npy ] && { L "덤프 $sp 있음"; continue; }
    while :; do stop; g=$(pick_gpu $NEED_DUMP); [ -n "$g" ] && break; sleep 120; done
    L "덤프 $sp GPU$g"
    env $(envfor $g) python tools/c2_temporal/dump_feats.py $sp $FD > $R/dump_$sp.log 2>&1 || { L "덤프 $sp 실패 → 중단"; exit 1; }
done
# ② 쌍·렌더(CPU)
for sp in fit held; do
    [ -f $FD/${sp}_render_S.npy ] && { L "쌍 $sp 있음"; continue; }
    L "쌍·렌더 $sp"; python tools/c2_temporal/pairs.py $FD $sp > $R/pairs_$sp.log 2>&1 || { L "쌍 $sp 실패 → 중단"; exit 1; }
done
# ③ 예측기 12 개
declare -A PIDS
for s in 0 1 2; do for arm in T O S NF; do
    [ -f $OUT/${arm}_s$s/held_err.npz ] && { L "$arm s$s 있음"; continue; }
    while :; do
        stop
        for p in "${!PIDS[@]}"; do kill -0 $p 2>/dev/null || { wait $p; rc=$?; [ $rc = 0 ] || { L "${PIDS[$p]} 실패 rc=$rc → 중단(나머지 끝나길 기다림)"; wait; exit 1; }; unset PIDS[$p]; }; done
        if [ ${#PIDS[@]} -lt 3 ]; then g=$(pick_gpu $NEED_FP); [ -n "$g" ] && break; fi
        sleep 90
    done
    L "예측기 $arm s$s GPU$g"
    env $(envfor $g) python tools/c2_temporal/fpred.py $FD $arm $s $OUT > $OUT/fpred_${arm}_s$s.log 2>&1 &
    PIDS[$!]="$arm s$s"; sleep 240     # 메모리 사용량이 잡힌 뒤 다음 선택
done; done
for p in "${!PIDS[@]}"; do wait $p || { L "${PIDS[$p]} 실패 → 중단"; exit 1; }; done
# ④ 판정
python tools/c2_temporal/screen_f0.py $OUT >> $LOG 2>&1 || { L "판정 실패"; exit 1; }
L "F0 판정 끝 → $OUT/screen_f0.json"
