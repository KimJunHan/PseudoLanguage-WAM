#!/bin/bash
# 수정(2026-11-01): 사용자 결정 "5. 학습돌려두자" — nuImages 사전학습 R50 백본으로 E3 1단계 100 에폭 처음부터, GPU 4장(DDP), EMA 함께 저장.
#   config configs/nuscenes/v2_teacher/stage1/train_e3_nuim_ddp4.py(= train_e3_ddp4.py + 백본 초기값만 nuImages), 출력 results/<run_name>/.
#   바탕: scripts/nuscenes/run_stage1_e3_ddp4_20261030.sh(독립 검토 2회 통과·실행 완료). 학습·재개·평가 부분은 그대로 두고 아래만 다르다.
#     (a) 1) 대기 대상: NAVSIM QA 대신 GPU1 nuScenes 2단계 일괄 실행(run_v2_teacher_s2_e3_20261031.sh)이 끝나고 GPU1 이 빌 때까지.
#     (b) 멈출 대상 추가(종전 체인은 사람이 미리 멈춰 두었다 — 이번엔 둘 다 돌고 있다):
#         - B2D 교사 체인(chain_b2d_teacher_after_qa.sh, GPU2): 1) QA 대기 단계에서만 멈춘다(그 뒤 단계면 [중단], 수동 확인).
#           QA 를 멈추기 '전에' 체인 트리째 끝낸다 — 체인은 QA 가 사라지면 로그의 마지막 줄을 보고 [중단]하기 때문(검토 지적 2026-10-31).
#         - NAVSIM 교사 체인(chain_navsim_teacher_after_qa.sh, GPU3): 3) SFT 중이면 체인 셸만 끝내고(SFT python 은 계속) 폴드별로
#           다음 latest 저장 직후 멈춘다(저장 간격 ~1.85 h, hold-out 평가가 끼면 ~2.4 h < NAV_CAP_S 9600 s). SFT 가 아닌 단계(병합·캐시)면 체인 트리째
#           끝낸다(체인 머리말: 재실행 시 끝난 단계 건너뜀, 끊긴 SFT 는 latest 에서 --resume, 캐시는 색인 기준 이어서).
#     (c) 정리: 처음에 돌고 있던 것만 다시 시작한다 — LiDAR·레이더·B2D QA(종전과 같음) → B2D 교사 체인(QA 재시작 뒤) → NAVSIM 교사 체인.
#     (d) EMA 변환에 --config(비저장 버퍼 확인, tools/ema_to_ckpt.py 2026-10-31 수정).
#   로그 results/cloud_ddp4_e3_nuim_stage1.log. ⚠ 실질 학습 — 사용자 승인(2026-11-01 "학습돌려두자").
set -u
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source /home1/irteam/data-vol1/hipad_env.sh > /dev/null
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
export PYTHONPATH=. OPENBLAS_CORETYPE=SkylakeX PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8
PYB=/home1/irteam/data-vol1/anaconda3/envs/hipad_bw/bin
CFG=configs/nuscenes/v2_teacher/stage1/train_e3_nuim_ddp4.py
TCFG=configs/nuscenes/v2_teacher/stage1/test_e3_nuim_ddp4.py
RUN=hipad_nusc_laq_v2_teacher_stage1_e3_nuim_ddp4
WD=results/$RUN
LOG=results/cloud_ddp4_e3_nuim_stage1.log
ST=results/.ddp4_e3_nuim_state
MAXIT=43900
MAX_RETRY=${MAX_RETRY:-5}
SENSOR_CAP_S=${SENSOR_CAP_S:-9000}
B2D_CAP_S=${B2D_CAP_S:-2700}
NAV_CAP_S=${NAV_CAP_S:-9600}   # 수정(2026-11-01): 검토 지적 — hold-out 평가가 낀 구간은 저장 간격 ~2.3–2.4 h(8,700 s). #이전 7800
GPU1_WAIT_H=${GPU1_WAIT_H:-18}
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
die() { log "[중단] $*"; exit 1; }
exec 7>"results/.ddp4_e3_nuim_stage1.lock"; flock -n 7 || { echo "이미 실행 중"; exit 1; }
[ -n "$(ls /proc/[0-9]*/cmdline 2>/dev/null | head -1)" ] || die "/proc 읽기 실패"
mkdir -p "$ST"; rm -f "$ST"/was_*

# ---- 프로세스 찾기·끝내기 (자기 셸 제외, pkill -f 금지; 패턴의 '\.' 때문에 grep 자신은 맞지 않는다) ----
pids_of() { local pat=$1 d p; for d in /proc/[0-9]*; do p=${d#/proc/}; [ "$p" = $$ ] && continue
    tr '\0' ' ' 2>/dev/null < $d/cmdline | grep -qE "$pat" && echo $p; done; return 0; }
# 수정(2026-11-01): 독립 검토 지적(치명) — 10-31 원본 cleanup 의 trap '' TERM 이 다시 띄운 작업 전부에 SIGTERM 무시(SIG_IGN)로
#   상속돼(실측 /proc/*/status SigIgn 0x4007·0x1005007: LiDAR·레이더·B2D QA·NAVSIM 체인·SFT) TERM 이 듣지 않는다.
#   멈추는 시점은 늘 '저장 직후'라 KILL 로 끝내도 잃는 것이 없다 → 트리 전체를 모아 STOP(부모·자식이 서로 반응할 틈을 없앰) → TERM → KILL.
tree_pids() { local p; for p in "$@"; do echo $p; tree_pids $(pgrep -P $p 2>/dev/null); done; }
kill_tree() { local all; all=$(tree_pids "$@"); [ -z "$all" ] && return 0
    kill -STOP $all 2>/dev/null; kill -TERM $all 2>/dev/null; kill -KILL $all 2>/dev/null; return 0; }
kill_shells() {   # 셸만 끝낸다(자식 python 은 고아로 계속). 셸의 sleep 자식도 끝낸다 — 잠금 fd 를 물려받아 재시작을 막기 때문(검토 지적 3)
    #   셸을 먼저 STOP — 그 사이 셸이 깨어나 새 sleep 을 띄우지 못하게(재검토 사소 1)
    local p s; [ $# -eq 0 ] && return 0; kill -STOP "$@" 2>/dev/null
    for p in "$@"; do for s in $(pgrep -P $p -x sleep 2>/dev/null); do kill -KILL $s 2>/dev/null; done; done
    kill -KILL "$@" 2>/dev/null; return 0; }
alive_any() { local p; for p in "$@"; do kill -0 $p 2>/dev/null && return 0; done; return 1; }
wait_gone() { local t=0; while alive_any "$@"; do t=$((t+5)); [ $t -ge 600 ] && return 1; sleep 5; done; return 0; }

declare -A WRAP PYP
WRAP[lidar]='^bash scripts/nuscenes/run_token_sensor\.sh lidar'
# 수정(2026-11-01): 검토 지적 7 — python 패턴은 명령줄 맨 앞(python 실행 파일)에 고정해 같은 문자열을 담은 bash -c 셸(tail·grep 등)이 걸리지 않게
PYH='^[^ ]*python[0-9.]* '
PYP[lidar]="${PYH}tools/train\.py configs/nuscenes/token_lidar/stage1/train\.py"
WRAP[radar]='^bash scripts/nuscenes/run_token_sensor\.sh radar'
PYP[radar]="${PYH}tools/train\.py configs/nuscenes/token_radar/stage1/train\.py"
WRAP[b2d]='^bash results/vla_teacher/b2d/run_qa_full_2fold_b2d_20261029\.sh'
PYP[b2d]="${PYH}tools/vla_teacher/train_qa_full\.py --fold [AB] --qa_dir data/vla_teacher/b2d/"
NAVCHAIN='^bash scripts/vla_teacher/chain_navsim_teacher_after_qa\.sh'
B2DCHAIN='^bash scripts/vla_teacher/chain_b2d_teacher_after_qa\.sh'
B2DCHAIN_LATE='tools/vla_teacher/(train_sft_b2d|merge_teacher_lora|extract_teacher_cache_b2d)\.py'   # B2D 체인 1) 뒤 단계의 python
NAVSFT="${PYH}tools/vla_teacher/train_sft\.py --navsim_sft_dir "
navsft_pat() { echo "${PYH}tools/vla_teacher/train_sft\.py --navsim_sft_dir [^ ]+ --fold $1 "; }
NAVM=results/vla_teacher
S2CHAIN='^bash scripts/nuscenes/run_v2_teacher_s2_e3_20261031\.sh'
TRAINPAT='tools/train\.py configs/nuscenes/v2_teacher/stage1/train_e3_nuim_ddp4\.py'
job_pids() { pids_of "${WRAP[$1]}"; pids_of "${PYP[$1]}"; }

TS=$(date +%m%d_%H%M)
start_job() {   # 잠금 fd 7 을 넘기지 않는다(7>&-). 이전 화면 로그는 보존(덮어쓰기 방지)
    case $1 in
    lidar|radar)
        for f in results/hipad_nusc_token_$1_stage1/train_stdout_try*.log; do [ -f "$f" ] && mv "$f" "${f%.log}.pre_nuim_$TS.log"; done
        CUDA_VISIBLE_DEVICES=0 HIPAD_ALLOW_GPU0=1 setsid nohup bash scripts/nuscenes/run_token_sensor.sh $1 \
            >> results/cloud_gpu0_token_$1.log 2>&1 < /dev/null 7>&- & ;;
    b2d)
        for F in A B; do f=results/vla_teacher/b2d/qa_full_fold$F.out; [ -f "$f" ] && mv "$f" "$f.pre_nuim_$TS"; done
        echo "[$(date)] nuScenes nuImages 1단계 4-GPU 학습 뒤 재개(--resume)" >> results/vla_teacher/b2d/qa_full_2fold.log
        setsid nohup bash results/vla_teacher/b2d/run_qa_full_2fold_b2d_20261029.sh >> results/vla_teacher/b2d/qa_full_2fold.nohup 2>&1 < /dev/null 7>&- & ;;
    b2dchain)
        echo "[$(date '+%F %T')] nuScenes nuImages 1단계 4-GPU 학습 종료 → 체인 재시작" >> results/vla_teacher/b2d/b2d_teacher_chain.log
        setsid nohup bash scripts/vla_teacher/chain_b2d_teacher_after_qa.sh > /dev/null 2>&1 < /dev/null 7>&- & ;;
    navchain)
        echo "[$(date '+%F %T')] nuScenes nuImages 1단계 4-GPU 학습 종료 → 체인 재시작" >> $NAVM/navsim_teacher_chain.log
        setsid nohup bash scripts/vla_teacher/chain_navsim_teacher_after_qa.sh >> $NAVM/navsim_teacher_chain.nohup 2>&1 < /dev/null 7>&- & ;;
    esac
    log "재시작: $1 PID $!"
}
# 수정(2026-11-01): 검토 지적 2 — 이전 프로세스가 끝나지 않았는데 다시 띄우면 같은 출력·GPU 에 둘이 돈다 → KILL 재시도 후에도 남으면 재시작하지 않는다
ensure_gone() {   # $1 이름, 나머지 PID — 끝났으면 0
    local name=$1; shift; [ $# -eq 0 ] && return 0
    kill_tree "$@"; wait_gone "$@" && return 0
    kill -KILL "$@" 2>/dev/null; sleep 30; alive_any "$@" || return 0
    log "[수동] 정리: $name 이전 프로세스($*)가 끝나지 않음 — 다시 시작하지 않는다"; return 1
}
check_started() {   # $1 이름 $2 패턴 — 15초 뒤 실제로 떠 있는지(잠금 실패로 조용히 끝나는 경우 알림)
    sleep 15; [ -n "$(pids_of "$2")" ] || log "[수동] 정리: $1 재시작 직후 프로세스가 없음 — 그 로그 확인 필요"
}
PAUSE_PIDS=""; TRAIN_PID=""; DONE_CLEANUP=0
cleanup() {
    # 정리 중 두 번째 신호로 재시작이 끊기지 않게. 수정(2026-11-01): 검토 지적(치명) — trap '' 는 다시 띄우는 작업에 SIGTERM 무시가
    #   상속되므로 명령을 건 trap 으로 바꾼다(명령 trap 은 exec 되는 자식에서 기본 동작으로 돌아간다). #이전 trap '' TERM INT HUP
    trap 'log "정리 중 신호 — 무시"' TERM INT HUP
    [ $DONE_CLEANUP = 1 ] && return 0; DONE_CLEANUP=1
    local p; for p in $PAUSE_PIDS; do kill_tree $p; done
    if [ -n "$TRAIN_PID" ] && kill -0 $TRAIN_PID 2>/dev/null; then
        log "정리: 학습 프로세스 그룹 $TRAIN_PID 종료"
        kill -TERM -- -$TRAIN_PID 2>/dev/null
        local t=0; while [ -n "$(pids_of "$TRAINPAT")" ]; do
            t=$((t+5)); [ $t -ge 300 ] && { kill -KILL -- -$TRAIN_PID 2>/dev/null; sleep 20; break; }; sleep 5; done
    fi
    local j
    for j in lidar radar b2d; do
        [ -f "$ST/was_$j" ] || continue
        # 래퍼가 살아 있으면 아직 멈추지 않은 것 → 그대로 둔다. 래퍼가 없으면(멈춤 도중 포함) 남은 학습 프로세스를 끝내고
        #   래퍼째 다시 시작한다(B2D 는 두 폴드를 함께 띄우므로 한 폴드만 살아 있어도 정리 후 재시작 — 마지막 저장부터 재개).
        if [ -n "$(pids_of "${WRAP[$j]}")" ]; then log "정리: $j 래퍼가 아직 돌고 있음(멈추기 전) — 그대로 둠"
        else
            ensure_gone "$j" $(pids_of "${PYP[$j]}") && { start_job $j; check_started "$j" "${WRAP[$j]}"; }
        fi
        rm -f "$ST/was_$j"
    done
    # B2D 교사 체인: QA 러너가 다시 뜬 뒤에(체인 1) 이 러너·학습 프로세스를 찾는다) 시작한다
    if [ -f "$ST/was_b2dchain" ]; then
        if [ -n "$(pids_of "$B2DCHAIN")" ]; then log "정리: B2D 교사 체인이 아직 돌고 있음(멈추기 전) — 그대로 둠"
        else sleep 60; start_job b2dchain; check_started "B2D 교사 체인" "$B2DCHAIN"; fi
        rm -f "$ST/was_b2dchain"
    fi
    # NAVSIM 교사 체인: 체인 셸이 없으면 남은 SFT python 을 끝내고(마지막 latest 부터 --resume) 체인째 다시 시작
    if [ -f "$ST/was_navchain" ]; then
        if [ -n "$(pids_of "$NAVCHAIN")" ]; then log "정리: NAVSIM 교사 체인이 아직 돌고 있음(멈추기 전) — 그대로 둠"
        else
            ensure_gone "NAVSIM SFT" $(pids_of "$NAVSFT") && { start_job navchain; check_started "NAVSIM 교사 체인" "$NAVCHAIN"; }
        fi
        rm -f "$ST/was_navchain"
    fi
}
trap cleanup EXIT
trap 'log "신호 수신 → 정리 후 종료"; exit 143' TERM INT HUP

log "=== E3 nuImages 백본 1단계 4-GPU 시작 준비 (config $CFG, 출력 $WD) ==="
[ -f "$CFG" ] && [ -f "$TCFG" ] || die "config 없음"
[ -f ckpts/cascade_mask_rcnn_r50_fpn_coco-20e_20e_nuim_20201009_124951-40963960.pth ] || die "nuImages 백본 가중치 없음"
[ -e "$WD/latest.pth" ] || [ -z "$(ls $WD/iter_*.pth 2>/dev/null)" ] || die "$WD 에 latest 없이 iter_*.pth 만 있음 — 확인 필요"

# 1) GPU1 nuScenes 2단계 일괄 실행 종료 대기 (최대 GPU1_WAIT_H 시간)
T1=$(date +%s); i=0
while [ -n "$(pids_of "$S2CHAIN")" ]; do
    [ $(( $(date +%s) - T1 )) -gt $(( GPU1_WAIT_H * 3600 )) ] && die "GPU1 2단계 일괄 실행이 ${GPU1_WAIT_H}시간 안에 끝나지 않음"
    [ $((i % 6)) = 0 ] && log "1) GPU1 2단계 일괄 실행 진행 중 — 대기 ($(tail -n 1 results/cloud_gpu1_s2_e3.log | cut -c1-100))"
    i=$((i + 1)); sleep 300
done
log "1) GPU1 2단계 일괄 실행 종료 확인: $(grep -E '^\[' results/cloud_gpu1_s2_e3.log | tail -n 1 | cut -c1-200)"

# 2) 기록 후 멈추기
T0=$(date +%s)
for j in lidar radar b2d; do
    # 래퍼는 살아 있는데 1단계/QA 학습 python 이 없으면(센서가 1단계 뒤 평가·2단계로 넘어감 등) 멈추면 그 단계가 처음부터
    #   다시 돌 수 있어 자동 처리하지 않고 멈춘다.
    if [ -n "$(pids_of "${WRAP[$j]}")" ] && [ -z "$(pids_of "${PYP[$j]}")" ]; then
        die "$j 래퍼는 돌지만 대상 학습 프로세스가 없음(다음 단계 진행 중?) — 수동 확인 필요"
    fi
    if [ -n "$(job_pids $j)" ]; then touch "$ST/was_$j"; log "2) $j 실행 중 — 멈출 대상"; else log "2) $j 실행 중 아님 — 대상 아님"; fi
done
if [ -n "$(pids_of "$B2DCHAIN")" ]; then
    [ -z "$(pids_of "$B2DCHAIN_LATE")" ] || die "B2D 교사 체인이 QA 대기(1) 단계를 지났음(SFT·병합·캐시 진행 중) — 수동 확인 필요"
    [ -f "$ST/was_b2d" ] || die "B2D 교사 체인은 도는데 B2D QA 가 없음 — 수동 확인 필요"
    touch "$ST/was_b2dchain"; log "2) B2D 교사 체인 실행 중(1단계 QA 대기) — 멈출 대상"
fi
NAV_SFT_STAGE=0
if [ -n "$(pids_of "$NAVCHAIN")" ] || [ -n "$(pids_of "$NAVSFT")" ]; then
    touch "$ST/was_navchain"
    [ -n "$(pids_of "$NAVSFT")" ] && NAV_SFT_STAGE=1
    log "2) NAVSIM 교사 체인 실행 중($([ $NAV_SFT_STAGE = 1 ] && echo 'SFT 단계' || echo 'SFT 아닌 단계')) — 멈출 대상"
fi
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
pause_fold() {   # $1 이름 $2 python 패턴 $3 출력 폴더 $4 대기 상한(s) — 원자 저장(latest.tmp→rename) 뒤 latest/trainer_state.pt 기준
    local name=$1 pat=$2 o=$3 cap=$4 saved=0
    while [ $(( $(date +%s) - T0 )) -lt $cap ]; do
        [ -z "$(pids_of "$pat")" ] && break
        if [ -f $o/latest/trainer_state.pt ] && [ $(stat -c %Y $o/latest/trainer_state.pt) -ge $T0 ] \
           && [ ! -e $o/latest.tmp ] && [ ! -e $o/latest.old ] && [ ! -e $o/best.tmp ] && [ ! -e $o/best.old ] && stable $o/latest/trainer_state.pt; then saved=1; break; fi
        sleep 30
    done
    log "2) $name: $([ $saved = 1 ] && echo "새 latest 저장 직후" || echo "저장 대기 상한(${cap}s)/프로세스 없음 — 마지막 저장 $(date -r $o/latest/trainer_state.pt '+%m-%d %H:%M' 2>/dev/null) 이후 진행은 버림") → 멈춤"
    kill_tree $(pids_of "$pat")
    wait_gone $(pids_of "$pat") || { log "2) $name: 10분 안에 끝나지 않음"; return 1; }
}
# 체인 먼저: B2D 체인은 트리째(1) 대기 중이라 자식은 sleep 뿐 — 자식이 체인 잠금 fd 를 물고 있으므로 트리째 끝내야 재시작 가능)
if [ -f "$ST/was_b2dchain" ]; then
    kill_tree $(pids_of "$B2DCHAIN"); wait_gone $(pids_of "$B2DCHAIN") || die "B2D 교사 체인이 끝나지 않음"
    log "2) B2D 교사 체인 종료(QA 대기 단계)"
fi
if [ -f "$ST/was_navchain" ]; then
    if [ $NAV_SFT_STAGE = 1 ]; then
        # 체인 셸(본체 + 폴드 하위 셸, 같은 명령줄)만 끝낸다 — 비대화형 bash 는 TERM 에 바로 끝나고 SFT python 은 고아로 계속 돈다
        kill_shells $(pids_of "$NAVCHAIN")   # 수정(2026-11-01): 검토 지적 — TERM 무시 상속 → KILL, sleep 자식 포함
        wait_gone $(pids_of "$NAVCHAIN") || die "NAVSIM 체인 셸이 끝나지 않음"
        log "2) NAVSIM 체인 셸 종료, SFT 는 계속(폴드별 저장 대기)"
    else
        kill_tree $(pids_of "$NAVCHAIN"); wait_gone $(pids_of "$NAVCHAIN") || die "NAVSIM 교사 체인이 끝나지 않음"
        log "2) NAVSIM 교사 체인 트리째 종료(SFT 아닌 단계 — 재실행 시 이어서)"
    fi
fi
PIDS=()
[ -f "$ST/was_lidar" ] && { pause_sensor lidar & PIDS+=($!); }
[ -f "$ST/was_radar" ] && { pause_sensor radar & PIDS+=($!); }
if [ -f "$ST/was_b2d" ]; then
    # 래퍼 셸만 먼저 끝낸다 — 트리째 끝내면 폴드 학습까지 바로 죽는다. 폴드 학습은 저장 직후 멈춘다.
    kill_shells $(pids_of "${WRAP[b2d]}")   # 수정(2026-11-01): 검토 지적 — TERM 무시 상속 → KILL
    wait_gone $(pids_of "${WRAP[b2d]}") || die "B2D 래퍼가 끝나지 않음"
    [ -n "$(pids_of "${PYP[b2d]}")" ] && log "2) B2D 래퍼 종료, 폴드 학습은 계속(저장 대기)"
    for F in A B; do
        pause_fold "B2D QA fold $F" "${PYH}tools/vla_teacher/train_qa_full\.py --fold $F --qa_dir data/vla_teacher/b2d/" \
            results/vla_teacher/b2d/qa_full_fold$F $B2D_CAP_S & PIDS+=($!)
    done
fi
if [ $NAV_SFT_STAGE = 1 ]; then
    for F in A B; do
        pause_fold "NAVSIM SFT fold $F" "$(navsft_pat $F)" $NAVM/navsim_sft_fold${F}_qa $NAV_CAP_S & PIDS+=($!)
    done
fi
PAUSE_PIDS="${PIDS[*]}"
for p in "${PIDS[@]}"; do wait $p || die "멈춤 단계 실패(PID $p)"; done
PAUSE_PIDS=""
[ -z "$(pids_of "$NAVSFT")" ] || die "NAVSIM SFT 프로세스가 남아 있음"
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
    CUDA_VISIBLE_DEVICES=0,1,2,3 setsid $PYB/torchrun --nproc_per_node=4 --master_port=29656 tools/train.py "$CFG" "${args[@]}" \
        > "$tlog" 2>&1 < /dev/null 7>&- &
    TRAIN_PID=$!
    wait $TRAIN_PID; rc=$?
    # 남은 프로세스(데이터 로더 워커·멈춘 rank)가 GPU·포트를 잡고 있지 않게 그룹째 정리
    kill -TERM -- -$TRAIN_PID 2>/dev/null
    for t in $(seq 1 24); do [ -z "$(pids_of "$TRAINPAT")" ] && break; sleep 5; done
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
CUDA_VISIBLE_DEVICES="" $PYB/python tools/ema_to_ckpt.py "$WD" $MAXIT --config "$CFG" >> "$LOG" 2>&1 || die "EMA 변환 실패"
( source scripts/common.sh; export CUDA_VISIBLE_DEVICES=1; run_eval "$TCFG" "$WD/iter_${MAXIT}_ema.pth" "evaluation/${RUN}_ema" ) >> "$LOG" 2>&1 \
    || die "EMA 가중치 평가 실패"
log "=== 완료: evaluation/$RUN, evaluation/${RUN}_ema ==="
