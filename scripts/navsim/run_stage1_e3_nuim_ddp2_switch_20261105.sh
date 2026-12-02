#!/bin/bash
# 수정(2026-11-06): ⚠ DEPRECATED — 쓰지 않음. 사용자 결정(2026-11-06): 1단계를 처음부터 GPU1+GPU3 DDP2 로 학습한다
#   (scripts/navsim/run_v2_teacher_e3_nuim_20261105.sh 가 직접 torchrun). 1 GPU → DDP 전환은 없다. 기록용으로만 남긴다.
echo "DEPRECATED(2026-11-06): 이 전환 스크립트는 쓰지 않는다 — scripts/navsim/run_v2_teacher_e3_nuim_20261105.sh 사용" >&2; exit 1   # 수정(2026-11-06): 실수 기동 방지
# 수정(2026-11-05): 사용자 결정 "nuScenes MCMC 체인(GPU1)이 끝나면 NAVSIM 1단계를 GPU1+GPU3 DDP 로 이어 간다" — 전환 스크립트(준비만, 미기동).
#   전제: scripts/navsim/run_v2_teacher_e3_nuim_20261105.sh(S1_MODE=1gpu)가 GPU3 에서 1단계(configs/navsim/v2_teacher/stage1/train_e3_nuim.py)를 학습 중.
#   순서
#     0) 정적 검사: 1 GPU / DDP config 의 유효 배치·총 step·warmup step·EMA 설정 일치(convert 도구가 다시 검사).
#     1) GPU1 이 빌 때까지 대기(계산 프로세스 0 개가 5 분 간격 2 회 연속) — nuScenes MCMC 체인 종료.
#     2) 1 GPU 런이 "다음" 에폭 체크포인트(iter_N.pth + ema_iter_N.pth)를 쓰면 곧바로 1 GPU 체인(bash)·학습 프로세스를 PID 로 멈춘다
#        (SINGLE_CHAIN_PID, SINGLE_TRAIN_PID 필수 — 이름으로 찾아 죽이지 않는다). 체인을 먼저 멈춰야 run_train 이 1 GPU 로 재개하지 않는다.
#     3) tools/navsim/convert_1gpu_to_ddp_ckpt.py: iter_N(= 4s) → DDP 폴더 iter_2s(+ema_iter_2s, latest). 가중치·AdamW·EMA 값 그대로.
#     4) DDP 학습(GPU1,3 · torchrun 2 · --launcher pytorch · latest 에서 재개 · 비수치 장애만 재시도) → iter_87102 + ema_iter_87102.
#     5) S1_MODE=ddp2 로 run_v2_teacher_e3_nuim_20261105.sh 를 다시 불러 2단계(GPU3)·추론·EPDMS 를 잇는다(2단계 load_from = DDP EMA).
#   반복 수·EMA·LR 대응(문서): docs/navsim_stage1_ddp2_switch.md
#   사용(승인 후): SINGLE_CHAIN_PID=<체인 bash PID> SINGLE_TRAIN_PID=<tools/train.py PID> \
#     setsid nohup bash scripts/navsim/run_stage1_e3_nuim_ddp2_switch_20261105.sh > results/cloud_navsim_s1_ddp2_switch.log 2>&1 < /dev/null &
#   ⚠ 독립 검토 2회 전 기동 금지.
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
set -e
C=configs/navsim/v2_teacher/stage1
CFG1=$C/train_e3_nuim.py
CFG2=$C/train_e3_nuim_ddp2.py
WD1=results/hipad_navsim_laq_v2_teacher_stage1_e3_nuim
WD2=results/hipad_navsim_laq_v2_teacher_stage1_e3_nuim_ddp2
PYB=$(dirname "$PY")
exec 6>"results/.navsim_s1_ddp2_switch.lock"; flock -n 6 || die "이 스크립트가 이미 실행 중"
[ -n "$SINGLE_CHAIN_PID" ] && [ -n "$SINGLE_TRAIN_PID" ] || die "SINGLE_CHAIN_PID·SINGLE_TRAIN_PID 필요(PID 로만 멈춘다)"
grep -q "run_v2_teacher_e3_nuim_20261105.sh" /proc/$SINGLE_CHAIN_PID/cmdline 2>/dev/null || die "SINGLE_CHAIN_PID=$SINGLE_CHAIN_PID 가 1 GPU 체인이 아니다"
tr '\0' ' ' < /proc/$SINGLE_TRAIN_PID/cmdline 2>/dev/null | grep -q "tools/train.py $CFG1" || die "SINGLE_TRAIN_PID=$SINGLE_TRAIN_PID 가 $CFG1 학습이 아니다"

cfg_val() {  # config 값 읽기(우리 config 파일만; 기존 체인 스크립트와 같은 방식)
    $PY - "$1" "$2" <<'PYEOF'
import sys
from mmcv import Config
c = Config.fromfile(sys.argv[1], import_custom_modules=False)
print(eval(sys.argv[2]))
PYEOF
}
M2=$(cfg_val $CFG2 "c.runner.max_iters") || die "DDP config 읽기 실패"
K1=$(cfg_val $CFG1 "c.optimizer_config.cumulative_iters"); K2=$(cfg_val $CFG2 "c.optimizer_config.cumulative_iters")
log "=== NAVSIM 1단계 DDP 전환 시작 (1 GPU 누적 $K1 → GPU 2장 누적 $K2, DDP max_iters $M2) ==="

# 1) GPU1 비기 대기
n_ok=0
while [ $n_ok -lt 2 ]; do
    a=$(nvidia-smi -i 1 --query-compute-apps=pid --format=csv,noheader) || die "nvidia-smi 실패"
    if [ -z "$a" ]; then n_ok=$((n_ok + 1)); else n_ok=0; log "GPU1 사용 중(PID $(echo $a | tr '\n' ' ')) → 5분 뒤"; fi
    sleep 300
done
log "GPU1 비었음"

# 2) 다음 에폭 체크포인트 직후 1 GPU 런 정지
last_n() { ls "$WD1"/iter_*.pth 2>/dev/null | grep -v _ema | sed 's/.*iter_\([0-9]*\)\.pth/\1/' | sort -n | tail -1; }
N0=$(last_n); N0=${N0:-0}
log "1 GPU 런 현재 마지막 체크포인트 iter_$N0 → 다음 체크포인트 대기"
while : ; do
    N=$(last_n); N=${N:-0}
    if [ "$N" -gt "$N0" ] && [ -f "$WD1/ema_iter_$N.pth" ]; then
        sleep 60   # 저장(원자적 rename) 직후 로그 기록 여유
        $PY -c "import torch,sys; torch.load(sys.argv[1], map_location='cpu', weights_only=False)" "$WD1/iter_$N.pth" || die "iter_$N.pth 읽기 실패"
        break
    fi
    kill -0 "$SINGLE_TRAIN_PID" 2>/dev/null || die "1 GPU 학습(PID $SINGLE_TRAIN_PID)이 이미 없다 — 상태 확인 후 수동 판단"
    sleep 60
done
log "체크포인트 iter_$N 확인 → 1 GPU 체인(PID $SINGLE_CHAIN_PID)·학습(PID $SINGLE_TRAIN_PID) 정지"
kill -TERM "$SINGLE_CHAIN_PID" 2>/dev/null || true
KIDS=$(pgrep -P "$SINGLE_TRAIN_PID" | tr '\n' ' ' || true)   # 데이터 로더 워커
kill -TERM "$SINGLE_TRAIN_PID" 2>/dev/null || true
for t in $(seq 1 60); do kill -0 "$SINGLE_TRAIN_PID" 2>/dev/null || break; sleep 5; done
for p in $SINGLE_TRAIN_PID $KIDS; do kill -0 "$p" 2>/dev/null && kill -KILL "$p" 2>/dev/null || true; done
sleep 10
[ -z "$(nvidia-smi -i 3 --query-compute-apps=pid --format=csv,noheader)" ] || die "GPU3 에 아직 프로세스가 있다 — 수동 확인"
NL=$(last_n); [ "$NL" = "$N" ] || die "정지 중 새 체크포인트(iter_$NL)가 생겼다 — 수동 확인"

# 3) 변환
CUDA_VISIBLE_DEVICES="" $PY tools/navsim/convert_1gpu_to_ddp_ckpt.py "$WD1" "$N" "$WD2" "$CFG1" "$CFG2" || die "체크포인트 변환 실패"

# 4) DDP 학습(GPU1,3)
export CUDA_VISIBLE_DEVICES=1,3
check_fp32 "$CFG2"
try=0
while : ; do
    R=$(readlink -f "$WD2/latest.pth"); n=$(basename "$R" .pth); n=${n#iter_}
    [ -f "$WD2/ema_iter_$n.pth" ] || die "재개 체크포인트 $R 의 EMA 짝이 없다"
    tlog="$WD2/train_stdout_try$try.log"
    log "TRAIN(DDP 2) $CFG2 → $WD2 (try $try/$MAX_RETRY, resume=$R)"
    setsid $PYB/torchrun --nproc_per_node=2 --master_port=29676 tools/train.py "$CFG2" --launcher pytorch --no-validate \
        --work-dir "$WD2" --seed 0 --resume-from "$R" > "$tlog" 2>&1 < /dev/null 6>&- &
    TP=$!; rc=0; wait $TP || rc=$?   # set -e 에서도 rc 를 받는다
    kill -TERM -- -$TP 2>/dev/null || true; sleep 30; kill -KILL -- -$TP 2>/dev/null || true
    [ $rc -eq 0 ] && [ -f "$WD2/iter_$M2.pth" ] && [ -f "$WD2/ema_iter_$M2.pth" ] && { log "TRAIN DONE $WD2"; break; }
    if tail -n 400 "$tlog" | grep -qiE "FloatingPointError|fp16 strict|non-finite|nan or inf|비유한|is not finite|유한하지 않|EMA 파일이 없다|EMA\] .*맞지 않다|EMA\] .*설정이 지금과 다르다"; then
        die "수치 문제 또는 EMA 재개 오류로 정지(rc=$rc, $tlog) — 재개하지 않음"
    fi
    try=$((try + 1)); [ $try -gt "$MAX_RETRY" ] && die "재시도 초과 rc=$rc ($tlog)"
    log "비정상 종료 rc=$rc → 60초 후 재개 ($try/$MAX_RETRY)"; sleep 60
done

# 5) 2단계 이후(GPU3) — 1 GPU 체인 스크립트를 S1_MODE=ddp2 로
flock -u 6
log "2단계 체인 시작(S1_MODE=ddp2)"
export CUDA_VISIBLE_DEVICES=3
S1_MODE=ddp2 exec bash scripts/navsim/run_v2_teacher_e3_nuim_20261105.sh
