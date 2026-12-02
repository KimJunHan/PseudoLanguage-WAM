#!/bin/bash
# 수정(2026-11-09): B2D 1단계 개방루프 평가(원 가중치·EMA)를 2단계 학습과 병렬로 GPU0(공용)에서 돌리는 분리 스크립트(새 파일, gap B-A3).
#   왜: 학생 체인(scripts/b2d/run_v2_teacher_e3_nuim_2026110{6,9}.sh)은 2단계 학습(약 3.3 일)이 끝난 뒤에야 1단계를 평가한다(eval_both $T1_CFG).
#       1단계가 망가졌어도 2단계를 다 쓴 뒤 알게 된다. 이 스크립트는 1단계 산출(EMA 변환 포함)이 생기고 2단계가 시작되면 곧바로 GPU0 에서 평가한다.
#   체인과 맞물리는 방식(체인 파일은 고치지 않는다):
#     - 출력 폴더는 체인과 같다: evaluation/<S1>_openloop, evaluation/<S1>_ema_openloop. 끝나면 체인과 같은 표식 .done 을 쓴다
#       → 체인의 eval_one 이 ".done 있음 → 넘어감" 으로 건너뛴다(같은 평가를 GPU2 에서 다시 하지 않음).
#     - 체인의 claim_dir 는 폴더에 체인 표식(.chain_b2d_v2_e3_nuim)이 없으면 정지한다 → 이 스크립트도 같은 표식을 쓴다(내용에 이 스크립트 이름 기록).
#     - 평가 명령은 체인과 같은 scripts/common.sh run_eval(같은 test config·체크포인트·--eval bbox·jsonfile_prefix, 출력 잠금 $out/.eval.lock).
#       같은 config·가중치라 GPU 만 다르다(평가 결과는 GPU 종류가 같으면(H200) 같은 값이어야 하며, 다르면 그 차이가 기록에 남는다).
#     - 체인 1단계 이름·iter 는 체인이 정한 방식 파일(results/.b2d_v2_e3_nuim_s1_mode: 1gpu|ddp2)과 그 방식 config 의 max_iters 로 정한다.
#     - 시작 조건: results/<S1>/iter_<M1>.pth·ema_iter_<M1>.pth·iter_<M1>_ema.pth 와 results/<S2>/.s2_init_from(체인이 EMA 변환을 끝내고
#       2단계를 시작했다는 표시)이 모두 있을 것. EMA 변환은 체인이 한다(이 스크립트는 변환하지 않음 → 같은 파일을 두 곳에서 쓰지 않음).
#     - 경합 방지: 2단계가 이미 끝났으면(results/<S2>/iter_<M2>.pth) 시작하지 않는다(체인이 곧 같은 평가를 시작하므로).
#       각 평가 직전에 다시 확인한다. 평가 중에 체인이 같은 폴더에 오면 run_eval 의 출력 잠금(flock -n)으로 체인 쪽이 멈춘다 →
#       2단계 3.3 일 동안 평가 2 회(각 ≈1 h 추정)가 끝나므로 실제로는 생기지 않지만, 생기면 체인을 다시 띄우면 .done 으로 넘어간다.
#   GPU0 규칙: HIPAD_ALLOW_GPU0=1 필수(scripts/common.sh check_gpu), 여유 VRAM ≥ NEED_GB 일 때만, 평가마다 /tmp/claude-500/gpu0_timing.lock 을 잡는다
#     (지연 측정 등 GPU0 단독 작업과 직렬화). 잠금은 기다린다(건너뛰지 않음).
#   사용(승인 뒤, 체인이 1단계를 시작한 뒤 아무 때나 — 조건이 갖춰질 때까지 30 분 간격으로 기다린다):
#     setsid nohup env HIPAD_ALLOW_GPU0=1 bash scripts/b2d/eval_s1_gpu0_parallel_20261109.sh > results/gpu0_b2d_s1_eval_20261109.log 2>&1 < /dev/null &
#   점검만: EVAL_DRYRUN=1 HIPAD_ALLOW_GPU0=1 bash scripts/b2d/eval_s1_gpu0_parallel_20261109.sh   (정적 검사 + 조건 1 회 확인 후 종료, GPU 미사용)
export CUDA_VISIBLE_DEVICES=0
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
set -e
DRY=${EVAL_DRYRUN:-0}
NEED_GB=${NEED_GB:-40}                 # B2D 1단계 평가 VRAM(미측정) — 첫 실행 로그의 최대 메모리로 고칠 것
POLL_S=${POLL_S:-1800}
GPU0_LOCK=/tmp/claude-500/gpu0_timing.lock
C=configs/b2d/v2_teacher
S1_BASE=hipad_b2d_laq_v2_teacher_stage1_e3_nuim      # 체인과 같은 값
S2_BASE=hipad_b2d_laq_v2_teacher_stage2_e3_nuim
S1_CFG_1GPU=$C/stage1/train_e3_nuim.py
S1_CFG_DDP2=$C/stage1/train_e3_nuim_ddp2.py
S2_CFG=$C/stage2/train_e3_nuim.py
T1_CFG=$C/stage1/test_e3_nuim.py
MODE_FILE=results/.b2d_v2_e3_nuim_s1_mode
OWN_MARK=.chain_b2d_v2_e3_nuim
S2_INIT=${S2_INIT:-ema}                # 체인과 같은 규칙(raw 면 2단계 이름 뒤에 _s1raw)
case "$S2_INIT" in ema|raw) ;; *) die "S2_INIT=$S2_INIT (ema 또는 raw)" ;; esac
case "$DRY" in 0|1) ;; *) die "EVAL_DRYRUN=$DRY (0 또는 1)" ;; esac
S2=$S2_BASE; [ "$S2_INIT" = raw ] && S2=${S2}_s1raw
[ "$CUDA_VISIBLE_DEVICES" = 0 ] || die "GPU0 전용 스크립트"
check_gpu 0                            # HIPAD_ALLOW_GPU0=1 이 아니면 여기서 정지
mkdir -p results
exec 8>"results/.b2d_s1_eval_gpu0.lock"; flock -n 8 || die "이 스크립트가 이미 실행 중(results/.b2d_s1_eval_gpu0.lock)"

cfg_val() {  # 체인과 같은 방식: custom_imports 없이 config 값만 읽는다
    $PY - "$1" "$2" <<'PYEOF'
import sys
from mmcv import Config
c = Config.fromfile(sys.argv[1], import_custom_modules=False)
print(eval(sys.argv[2]))
PYEOF
}

# ---------------------------------------------------------------- 정적 검사
for f in $S1_CFG_1GPU $S1_CFG_DDP2 $S2_CFG $T1_CFG tools/test.py; do [ -f "$f" ] || die "없음: $f"; done
M1G=$(cfg_val $S1_CFG_1GPU "c.runner.max_iters") || die "1단계 config 읽기 실패"
M1D=$(cfg_val $S1_CFG_DDP2 "c.runner.max_iters") || die "1단계 DDP2 config 읽기 실패"
M2=$(cfg_val $S2_CFG "c.runner.max_iters") || die "2단계 config 읽기 실패"
RN=$(cfg_val $S1_CFG_1GPU "c.run_name") || die "1단계 run_name 읽기 실패"
[ "$RN" = "$S1_BASE" ] || die "1단계 config run_name $RN != $S1_BASE (체인 이름 규칙과 다름)"
TB=$(cfg_val $T1_CFG "c.model.head.onedecoder_head.get('task_specific_ffn_norm')") || die "test config 읽기 실패"
[ "$TB" = True ] || die "$T1_CFG 가 E3(task_specific_ffn_norm) 가 아니다 — 학습 config 와 구조 불일치"
log "정적 검사 OK: M1(1gpu) $M1G, M1(ddp2) $M1D, M2 $M2, test $T1_CFG, S2 = $S2"

# ---------------------------------------------------------------- 시작 조건
S1=""; M1=""
s1_ready() {
    [ -f "$MODE_FILE" ] || { log "  방식 파일 없음($MODE_FILE) — 체인이 1단계를 아직 시작하지 않음"; return 1; }
    case "$(cat "$MODE_FILE")" in
        1gpu) S1=$S1_BASE; M1=$M1G ;;
        ddp2) S1=${S1_BASE}_ddp2; M1=$M1D ;;
        *) die "$MODE_FILE 내용 '$(cat "$MODE_FILE")' (1gpu|ddp2 기대)" ;;
    esac
    local wd=results/$S1 f
    for f in "$wd/iter_$M1.pth" "$wd/ema_iter_$M1.pth" "$wd/iter_${M1}_ema.pth" "results/$S2/.s2_init_from"; do
        [ -f "$f" ] || { log "  아직 없음: $f"; return 1; }
    done
    return 0
}
s2_not_done() { [ ! -f "results/$S2/iter_$M2.pth" ]; }

while ! s1_ready; do
    [ "$DRY" = 1 ] && { log "[DRYRUN] 1단계 산출·2단계 시작 표시 아직 없음(실제 실행이면 ${POLL_S}초 간격 대기) — 종료"; exit 0; }
    log "1단계 산출 대기 → ${POLL_S}초 뒤 다시"; sleep "$POLL_S"
done
log "1단계 = results/$S1 (iter $M1), 2단계 시작 가중치 = $(cat results/$S2/.s2_init_from)"
s2_not_done || die "2단계가 이미 끝났다(results/$S2/iter_$M2.pth) — 체인이 곧 같은 평가를 하므로 시작하지 않는다"
[ "$DRY" = 1 ] && { log "[DRYRUN] 조건 충족 — 실제 실행이면 평가 2 회 시작. 종료"; exit 0; }

gpu0_free_gb() { echo $(( $(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits | head -1) / 1024 )); }

eval_gpu0() {  # $1 체크포인트, $2 출력 폴더 — 체인 eval_one 과 같은 표식 규칙(+ GPU0 잠금·여유 확인)
    local ck=$1 out=$2 fr
    if [ -e "$out" ] && [ ! -f "$out/$OWN_MARK" ]; then die "$out 가 이미 있고 체인 표식($OWN_MARK)이 없다 — 덮어쓰지 않음"; fi
    [ -f "$out/.done" ] && { log "$out 평가 이미 완료 — 넘어감"; return 0; }
    s2_not_done || die "2단계가 끝났다 — $out 평가는 체인에 맡긴다"
    mkdir -p "$out"; [ -f "$out/$OWN_MARK" ] || echo "$(date) $0 pid $$ (GPU0 병렬 1단계 평가)" > "$out/$OWN_MARK"
    while fr=$(gpu0_free_gb); [ "$fr" -lt "$NEED_GB" ]; do log "GPU0 여유 ${fr} GiB < ${NEED_GB} GiB → 10분 뒤"; sleep 600; done
    log "GPU0 여유 ${fr} GiB — $GPU0_LOCK 대기 후 평가: $ck → $out"
    exec 6>"$GPU0_LOCK"; flock 6
    log "GPU0 잠금 획득"
    run_eval "$T1_CFG" "$ck" "$out" || { exec 6>&-; die "$out 평가 실패"; }
    exec 6>&-
    touch "$out/.done"
    log "$out 완료(.done) — GPU0 잠금 해제"
}

eval_gpu0 "results/$S1/iter_$M1.pth" "evaluation/${S1}_openloop"
eval_gpu0 "results/$S1/iter_${M1}_ema.pth" "evaluation/${S1}_ema_openloop"
log "=== B2D 1단계 평가(GPU0) 완료: evaluation/${S1}_openloop, evaluation/${S1}_ema_openloop — 체인은 이 둘을 .done 으로 건너뛴다 ==="
