#!/bin/bash
# 수정(2026-10-30): 사용자 결정 — 마지막 nuScenes 1단계 = E3 100 에폭 처음부터, GPU 4장 전부(DDP), EMA 함께 저장, TF32 끔.
#   config configs/nuscenes/v2_teacher/stage1/train_e3_ddp4.py (1 GPU × 누적 4 와 같은 표본 구성), 출력 results/<run_name>/.
#   순서
#     1) NAVSIM 교사 QA(GPU3) 종료 대기 — 체인(SFT 이후)은 이미 멈춰 두었다(1단계 뒤 다시 시작).
#     2) 돌고 있는 작업을 기록하고(state 폴더 was_*), 각자 "다음 저장 직후"에 멈춘다. 대기 상한을 넘으면 그냥 멈춘다
#        (마지막 저장 이후 진행만 잃음): GPU0 LiDAR·레이더 1단계(상한 SENSOR_CAP_S, 저장 간격 ~1.9 h 보다 길게),
#        GPU2 B2D QA 2폴드(폴드별, 상한 B2D_CAP_S — 다음 저장이 ~4 h 뒤라 GPU 4장을 그만큼 묶지 않는다).
#     3) GPU 4장에 계산 프로세스가 없음을 확인 → torchrun 4 프로세스(자체 프로세스 그룹) 학습. 비정상 종료 시 재개
#        (latest.pth 를 못 읽으면 EMA 짝이 있는 더 이전 iter_*.pth), 수치 문제·EMA 재개 오류면 멈춤.
#     4) 끝나면(성공·실패·신호 모두) 학습 그룹을 먼저 끝낸 뒤, "처음에 돌고 있었고 지금 없는" 작업만 다시 시작
#        (로그 보존 후): LiDAR·레이더(GPU0), B2D QA(GPU2, --resume 자동), NAVSIM 교사 체인(GPU3, 이미 돌면 생략).
#     5) 성공 시 GPU1 평가: 원 가중치 iter_43900 → EMA 가중치 iter_43900_ema(tools/ema_to_ckpt.py).
#   로그 results/cloud_ddp4_e3_stage1.log. ⚠ 실질 학습 — 사용자 승인(2026-10-30 "4장 모두", "계속 진행하자").
#   2차 수정(2026-10-30): 독립 검토 2건 반영(잠금 상속, 실패 시 재시작 누락, 대기 무한·PID 고정, 폴드 순차, 신호 처리,
#     로그 덮어쓰기, 재개 파일 손상, 평가 순서·로그).
set -u
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source /home1/irteam/data-vol1/hipad_env.sh > /dev/null
export PYTHONPATH=. OPENBLAS_CORETYPE=SkylakeX PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8
PYB=/home1/irteam/data-vol1/anaconda3/envs/hipad_bw/bin
CFG=configs/nuscenes/v2_teacher/stage1/train_e3_ddp4.py
TCFG=configs/nuscenes/v2_teacher/stage1/test_e3_ddp4.py
RUN=hipad_nusc_laq_v2_teacher_stage1_e3_ddp4
WD=results/$RUN
LOG=results/cloud_ddp4_e3_stage1.log
ST=results/.ddp4_e3_state
MAXIT=43900
MAX_RETRY=${MAX_RETRY:-5}
SENSOR_CAP_S=${SENSOR_CAP_S:-9000}
B2D_CAP_S=${B2D_CAP_S:-2700}
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
die() { log "[중단] $*"; exit 1; }
exec 7>"results/.ddp4_e3_stage1.lock"; flock -n 7 || { echo "이미 실행 중"; exit 1; }
mkdir -p "$ST"; rm -f "$ST"/was_*   # 이전 실행이 비정상 종료해 남긴 기록 제거(재검토 지적 2)

# ---- 프로세스 찾기·끝내기 (자기 셸 제외, pkill -f 금지; 패턴의 '\.' 때문에 grep 자신은 맞지 않는다) ----
pids_of() { local pat=$1 d p; for d in /proc/[0-9]*; do p=${d#/proc/}; [ "$p" = $$ ] && continue
    tr '\0' ' ' < $d/cmdline 2>/dev/null | grep -qE "$pat" && echo $p; done; return 0; }
kill_tree() { local p c; for p in "$@"; do for c in $(pgrep -P $p 2>/dev/null); do kill_tree $c; done; kill -TERM $p 2>/dev/null; done; return 0; }
alive_any() { local p; for p in "$@"; do kill -0 $p 2>/dev/null && return 0; done; return 1; }
wait_gone() { local t=0; while alive_any "$@"; do t=$((t+5)); [ $t -ge 600 ] && return 1; sleep 5; done; return 0; }

declare -A WRAP PYP
WRAP[lidar]='^bash scripts/nuscenes/run_token_sensor\.sh lidar'
PYP[lidar]='tools/train\.py configs/nuscenes/token_lidar/stage1/train\.py'
WRAP[radar]='^bash scripts/nuscenes/run_token_sensor\.sh radar'
PYP[radar]='tools/train\.py configs/nuscenes/token_radar/stage1/train\.py'
WRAP[b2d]='^bash results/vla_teacher/b2d/run_qa_full_2fold_b2d_20261029\.sh'
PYP[b2d]='tools/vla_teacher/train_qa_full\.py --fold [AB] --qa_dir data/vla_teacher/b2d/'
CHAIN='^bash scripts/vla_teacher/chain_navsim_teacher_after_qa\.sh'
job_pids() { pids_of "${WRAP[$1]}"; pids_of "${PYP[$1]}"; }

TS=$(date +%m%d_%H%M)
start_job() {   # 잠금 fd 7 을 넘기지 않는다(7>&-). 이전 화면 로그는 보존(덮어쓰기 방지)
    case $1 in
    lidar|radar)
        for f in results/hipad_nusc_token_$1_stage1/train_stdout_try*.log; do [ -f "$f" ] && mv "$f" "${f%.log}.pre_ddp4_$TS.log"; done
        CUDA_VISIBLE_DEVICES=0 HIPAD_ALLOW_GPU0=1 setsid nohup bash scripts/nuscenes/run_token_sensor.sh $1 \
            >> results/cloud_gpu0_token_$1.log 2>&1 < /dev/null 7>&- & ;;
    b2d)
        for F in A B; do f=results/vla_teacher/b2d/qa_full_fold$F.out; [ -f "$f" ] && mv "$f" "$f.pre_ddp4_$TS"; done
        echo "[$(date)] nuScenes 1단계 4-GPU 학습 뒤 재개(--resume)" >> results/vla_teacher/b2d/qa_full_2fold.log
        setsid nohup bash results/vla_teacher/b2d/run_qa_full_2fold_b2d_20261029.sh >> results/vla_teacher/b2d/qa_full_2fold.nohup 2>&1 < /dev/null 7>&- & ;;
    esac
    log "재시작: $1 PID $!"
}
PAUSE_PIDS=""; TRAIN_PID=""; DONE_CLEANUP=0
cleanup() {
    trap '' TERM INT HUP   # 정리 중 두 번째 신호로 재시작이 끊기지 않게(재검토 지적 3)
    [ $DONE_CLEANUP = 1 ] && return 0; DONE_CLEANUP=1
    local p; for p in $PAUSE_PIDS; do kill_tree $p; done
    if [ -n "$TRAIN_PID" ] && kill -0 $TRAIN_PID 2>/dev/null; then
        log "정리: 학습 프로세스 그룹 $TRAIN_PID 종료"
        kill -TERM -- -$TRAIN_PID 2>/dev/null
        local t=0; while [ -n "$(pids_of 'tools/train\.py configs/nuscenes/v2_teacher/stage1/train_e3_ddp4\.py')" ]; do
            t=$((t+5)); [ $t -ge 300 ] && { kill -KILL -- -$TRAIN_PID 2>/dev/null; sleep 20; break; }; sleep 5; done
    fi
    local j
    for j in lidar radar b2d; do
        [ -f "$ST/was_$j" ] || continue
        # 래퍼가 살아 있으면 아직 멈추지 않은 것 → 그대로 둔다. 래퍼가 없으면(멈춤 도중 포함) 남은 학습 프로세스를 끝내고
        #   래퍼째 다시 시작한다(B2D 는 두 폴드를 함께 띄우므로 한 폴드만 살아 있어도 정리 후 재시작 — 마지막 저장부터 재개).
        if [ -n "$(pids_of "${WRAP[$j]}")" ]; then log "정리: $j 래퍼가 아직 돌고 있음(멈추기 전) — 그대로 둠"
        else
            kill_tree $(pids_of "${PYP[$j]}"); wait_gone $(pids_of "${PYP[$j]}") || log "정리: $j 학습 프로세스가 10분 안에 끝나지 않음"
            start_job $j
        fi
        rm -f "$ST/was_$j"
    done
    if [ -z "$(pids_of "$CHAIN")" ]; then
        echo "[$(date '+%F %T')] nuScenes 1단계 4-GPU 학습 종료 → 체인 재시작" >> results/vla_teacher/navsim_teacher_chain.log
        setsid nohup bash scripts/vla_teacher/chain_navsim_teacher_after_qa.sh >> results/vla_teacher/navsim_teacher_chain.nohup 2>&1 < /dev/null 7>&- &
        log "재시작: NAVSIM 교사 체인 PID $!"
    fi
}
trap cleanup EXIT
trap 'log "신호 수신 → 정리 후 종료"; exit 143' TERM INT HUP

log "=== E3 1단계 4-GPU 시작 준비 (config $CFG, 출력 $WD) ==="
[ -f "$CFG" ] && [ -f "$TCFG" ] || die "config 없음"

# 1) NAVSIM QA 종료 대기 (최대 8시간)
for i in $(seq 1 96); do
    [ -z "$(pids_of '^bash scripts/vla_teacher/run_qa_navsim\.sh ')" ] && break
    [ $((i % 6)) = 1 ] && log "1) NAVSIM QA 진행 중 — 대기"
    sleep 300
done
[ -z "$(pids_of '^bash scripts/vla_teacher/run_qa_navsim\.sh ')" ] || die "NAVSIM QA 가 8시간 안에 끝나지 않음"
log "1) NAVSIM QA 종료 확인"

# 2) 기록 후 멈추기
T0=$(date +%s)
for j in lidar radar b2d; do
    # 래퍼는 살아 있는데 1단계/QA 학습 python 이 없으면(센서가 1단계 뒤 평가·2단계로 넘어감 등) 멈추면 그 단계가 처음부터
    #   다시 돌 수 있어 자동 처리하지 않고 멈춘다(재검토 지적 2).
    if [ -n "$(pids_of "${WRAP[$j]}")" ] && [ -z "$(pids_of "${PYP[$j]}")" ]; then
        die "$j 래퍼는 돌지만 대상 학습 프로세스가 없음(다음 단계 진행 중?) — 수동 확인 필요"
    fi
    if [ -n "$(job_pids $j)" ]; then touch "$ST/was_$j"; log "2) $j 실행 중 — 멈출 대상"; else log "2) $j 실행 중 아님 — 대상 아님"; fi
done
stable() { local a b; a=$(stat -c %s "$1" 2>/dev/null) || return 1; sleep 60; b=$(stat -c %s "$1" 2>/dev/null) || return 1; [ "$a" = "$b" ]; }
pause_sensor() {   # $1 lidar|radar
    local m=$1 d=results/hipad_nusc_token_$1_stage1 base f py saved=0
    base=$(ls -t $d/iter_*.pth 2>/dev/null | head -1)
    while [ $(( $(date +%s) - T0 )) -lt $SENSOR_CAP_S ]; do
        py=$(pids_of "${PYP[$m]}"); [ -z "$py" ] && break        # 1단계 학습이 이미 끝났거나 죽음 → 바로 멈춤
        f=$(ls -t $d/iter_*.pth 2>/dev/null | head -1)
        if [ -n "$f" ] && [ "$f" != "$base" ] && [ $(stat -c %Y "$f") -ge $T0 ] && stable "$f"; then saved=1; break; fi
        sleep 30
    done
    log "2) $m: $([ $saved = 1 ] && echo "새 체크포인트 $(basename $f) 저장 직후" || echo "저장 대기 상한/학습 없음") → 멈춤"
    kill_tree $(pids_of "${WRAP[$m]}"); sleep 1; kill_tree $(pids_of "${PYP[$m]}")
    wait_gone $(job_pids $m) || { log "2) $m: 10분 안에 끝나지 않음"; return 1; }
}
pause_b2d_fold() {   # $1 A|B — 원자 저장(latest.tmp→rename) 뒤 trainer_state.pt 를 latest/ 에 쓰는 이전 저장 루틴 기준
    local F=$1 o=results/vla_teacher/b2d/qa_full_fold$1 pat saved=0
    pat="tools/vla_teacher/train_qa_full\.py --fold $F --qa_dir data/vla_teacher/b2d/"
    while [ $(( $(date +%s) - T0 )) -lt $B2D_CAP_S ]; do
        [ -z "$(pids_of "$pat")" ] && break
        if [ -f $o/latest/trainer_state.pt ] && [ $(stat -c %Y $o/latest/trainer_state.pt) -ge $T0 ] \
           && [ ! -e $o/latest.tmp ] && [ ! -e $o/latest.old ] && stable $o/latest/trainer_state.pt; then saved=1; break; fi
        sleep 30
    done
    log "2) B2D fold $F: $([ $saved = 1 ] && echo "새 latest 저장 직후" || echo "저장 대기 상한(${B2D_CAP_S}s) — 마지막 저장 $(date -r $o/latest/trainer_state.pt '+%m-%d %H:%M' 2>/dev/null) 이후 진행은 버림") → 멈춤"
    kill_tree $(pids_of "$pat")
    wait_gone $(pids_of "$pat") || { log "2) B2D fold $F: 10분 안에 끝나지 않음"; return 1; }
}
PIDS=()
[ -f "$ST/was_lidar" ] && { pause_sensor lidar & PIDS+=($!); }
[ -f "$ST/was_radar" ] && { pause_sensor radar & PIDS+=($!); }
if [ -f "$ST/was_b2d" ]; then
    # 래퍼 셸(본체 + 폴드 하위 셸, 같은 명령줄)만 먼저 끝낸다 — 트리째 끝내면 폴드 학습까지 바로 죽는다(재검토 지적 1).
    #   비대화형 bash 는 TERM 에 바로 끝나고 학습 python 은 고아로 계속 돈다 → 폴드별로 저장 직후 멈춘다('종료/완료' 기록도 안 남음).
    kill -TERM $(pids_of "${WRAP[b2d]}") 2>/dev/null
    wait_gone $(pids_of "${WRAP[b2d]}") || die "B2D 래퍼가 끝나지 않음"
    [ -n "$(pids_of "${PYP[b2d]}")" ] && log "2) B2D 래퍼 종료, 폴드 학습은 계속(저장 대기)"
    pause_b2d_fold A & PIDS+=($!)
    pause_b2d_fold B & PIDS+=($!)
fi
PAUSE_PIDS="${PIDS[*]}"
for p in "${PIDS[@]}"; do wait $p || die "멈춤 단계 실패(PID $p)"; done
PAUSE_PIDS=""
log "2) 멈춤 완료"

# 3) GPU 4장 비었는지 확인(계산 프로세스 0, 최대 30분 대기)
for i in $(seq 1 60); do
    [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c .)" = 0 ] && nvidia-smi > /dev/null 2>&1 && break
    sleep 30
done
nvidia-smi > /dev/null 2>&1 && [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c .)" = 0 ] || die "GPU 에 다른 계산 프로세스가 남아 있음: $(nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader | tr '\n' ' ')"
log "3) GPU 4장 비어 있음 확인 → 학습 시작"

resume_ckpt() {   # 읽히는 latest.pth, 아니면 EMA 짝(ema_iter_N)이 있는 가장 새 iter_N.pth
    local c n
    for c in "$WD/latest.pth" $(ls -t "$WD"/iter_*.pth 2>/dev/null | grep -v _ema); do
        [ -f "$c" ] || continue
        n=$(basename "$(readlink -f "$c")" .pth); n=${n#iter_}
        [ -f "$WD/ema_iter_$n.pth" ] || continue
        $PYB/python -c "import torch,sys; torch.load(sys.argv[1], map_location='cpu', weights_only=False)" "$c" 2>/dev/null && { echo "$c"; return 0; }
        log "재개 후보 $c 를 읽지 못함 — 이전 체크포인트 확인" >&2
    done
    return 0
}
try=0
while :; do
    args=(--launcher pytorch --no-validate --work-dir "$WD" --seed 0)
    R=$(resume_ckpt); [ -n "$R" ] && args+=(--resume-from "$R")
    tlog="$WD/train_stdout_try$try.log"; mkdir -p "$WD"
    log "TRAIN $CFG → $WD (try $try/$MAX_RETRY, resume=${R:-none})"
    CUDA_VISIBLE_DEVICES=0,1,2,3 setsid $PYB/torchrun --nproc_per_node=4 --master_port=29655 tools/train.py "$CFG" "${args[@]}" \
        > "$tlog" 2>&1 < /dev/null 7>&- &
    TRAIN_PID=$!
    wait $TRAIN_PID; rc=$?
    # 남은 프로세스(데이터 로더 워커·멈춘 rank)가 GPU·포트를 잡고 있지 않게 그룹째 정리(재검토 지적 3)
    kill -TERM -- -$TRAIN_PID 2>/dev/null
    for t in $(seq 1 24); do [ -z "$(pids_of 'tools/train\.py configs/nuscenes/v2_teacher/stage1/train_e3_ddp4\.py')" ] && break; sleep 5; done
    kill -KILL -- -$TRAIN_PID 2>/dev/null; TRAIN_PID=""
    [ $rc -eq 0 ] && [ -f "$WD/iter_$MAXIT.pth" ] && [ -f "$WD/ema_iter_$MAXIT.pth" ] && { log "TRAIN DONE $WD"; break; }
    if tail -n 400 "$tlog" | grep -qiE "FloatingPointError|fp16 strict|non-finite|nan or inf|비유한|is not finite|유한하지 않|EMA 파일이 없다|EMA\] .*맞지 않다|EMA\] .*설정이 지금과 다르다"; then
        die "수치 문제 또는 EMA 재개 오류로 정지(rc=$rc, $tlog) — 재개하지 않음"
    fi
    try=$((try + 1)); [ $try -gt "$MAX_RETRY" ] && die "재시도 초과 rc=$rc ($tlog)"
    log "비정상 종료 rc=$rc → 60초 후 재개 ($try/$MAX_RETRY)"; sleep 60
done

# 4) 멈춘 작업 재시작
cleanup

# 5) 평가(GPU1): 원 가중치 먼저, 그다음 EMA (common.sh 는 하위 셸에서만 — log/die 덮어쓰기 방지)
( source scripts/common.sh; export CUDA_VISIBLE_DEVICES=1; run_eval "$TCFG" "$WD/iter_$MAXIT.pth" "evaluation/$RUN" ) >> "$LOG" 2>&1 \
    || die "원 가중치 평가 실패"
log "원 가중치 평가 완료: evaluation/$RUN"
$PYB/python tools/ema_to_ckpt.py "$WD" $MAXIT >> "$LOG" 2>&1 || die "EMA 변환 실패"
( source scripts/common.sh; export CUDA_VISIBLE_DEVICES=1; run_eval "$TCFG" "$WD/iter_${MAXIT}_ema.pth" "evaluation/${RUN}_ema" ) >> "$LOG" 2>&1 \
    || die "EMA 가중치 평가 실패"
log "=== 완료: evaluation/$RUN, evaluation/${RUN}_ema ==="
