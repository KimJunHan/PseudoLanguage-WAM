#!/bin/bash
# 수정(2026-11-12): GPU3 병행 사본 — 원 체인(mcmc_sft_navsim_vz0_b32_20261112.sh, GPU1)은 RUNS 5개를 차례로 돈다(약 8.5 h × 5).
#   NAVSIM 2단계 체인이 끝나 GPU3 가 비므로, 이 사본이 GPU3 에서 RUNS 일부(기본 "mcmc:1 mcmc:2" — 원 체인이 먼저 닿는 쪽부터)를 먼저 학습·평가한다.
#   원 체인과 다른 점: (1) 잠금 파일 이름(_g3), (2) 덤프·정답 생성은 하지 않고 원 체인의 $TARGET_DIR/.gen_done 을 기다린다,
#   (3) 기본 GPU=3, RUNS="mcmc:2 mcmc:1". 폴더 이름·표식(OWN_MARK)은 원 체인과 같아 원 체인이 나중에 같은 군:시드에 오면
#   "학습 이미 완료 — 넘어감"·.infer_done·.epdms_done 으로 건너뛴다(정답 생성 완료 T 기준: 사본 mcmc:1 ≈T+8 h·mcmc:2 ≈T+15.5 h 끝, 원 체인 mcmc:1 ≈T+22 h·mcmc:2 ≈T+29 h 도달). 같은 군:시드를 두 체인이 동시에 학습하는 것은 막는 장치가 없다 → T+20 h 전 사본 진행을 확인.
#   사용: setsid nohup bash scripts/navsim/mcmc_sft_navsim_vz0_b32_g3_20261112.sh > results/cloud_gpu3_navsim_mcmc_sft_vz0_b32.log 2>&1 < /dev/null &
GPU=${GPU:-3}
RUNS=${RUNS:-"mcmc:1 mcmc:2"}   # 검토 A: 원 체인이 먼저 닿는 mcmc:1 을 먼저(여유 약 14 h)
# 수정(2026-11-12): 새 체인(기동하지 않음; 기동은 사용자 승인 사항) — scripts/navsim/run_mcmc_sft_navsim.sh(무수정) 의 복사본.
#   기반 모델을 새 NAVSIM 2단계 results/hipad_navsim_laq_v2_teacher_stage2_e3_nuim_gtfilt_vz0_b32(129,060 iter,
#   configs/navsim/v2_teacher/stage2/train_e3_nuim_gtfilt_vz0_b32.py; 2단계 체인 scripts/navsim/run_s2_vz0_b32_after_s1_g3_20261111.sh)로 바꾼다.
#   파일 이름은 run_mcmc_sft_ 로 시작하지 않는다 — B2D·NAVSIM 학생 체인의 GPU1 대기(pgrep '^bash [^ ]*run_mcmc_sft_')에 걸리지 않게.
#   원본에서 바뀐 것:
#   (a) 이름: S2/S2_CFG = vz0_b32 2단계, TEST_CFG = stage2/test_e3_nuim_gtfilt_vz0_b32.py(vz0 모델 구조 평가 짝),
#       SFT config 폴더 SC = stage2/mcmc_sft_vz0_b32(검사 tools/mcmc_sft/check_sft_configs_navsim_vz0_b32.py),
#       DUMP_DIR/TARGET_DIR/결과·평가 폴더(…_stage3_gtfilt_vz0_b32_sft_<군>_s<시드>)/표식 .chain_navsim_mcmc_sft_vz0_b32/
#       잠금 results/.navsim_mcmc_sft_vz0_b32_chain.lock 모두 새 이름(옛 체인 산출물과 겹치지 않음).
#   (b) GPU 를 환경 변수 GPU(1 또는 3, 기본 3)로 고른다. 덤프·학습·추론이 모두 그 GPU 하나만 쓴다(CUDA_DEVICE_ORDER=PCI_BUS_ID).
#   (c) 2단계 EMA 대기: GPU=3 이면 원본과 같다(EMA 파일 + 2단계 체인 잠금 풀림). GPU≠3 이면 잠금 대신
#       iter_129060.pth·ema_iter_129060.pth 있음 + 2단계 체인 로그에 "TRAIN DONE results/$S2" + iter_129060_ema.pth 있음·60초 크기 불변 +
#       (S2_EMA_SELF_CONVERT=0, 기본) 2단계 체인 로그의 "[ema_to_ckpt] results/$S2/iter_129060_ema.pth:" 변환 완료 줄.
#       S2_EMA_SELF_CONVERT=1 이면 변환본이 없을 때 이 체인이 CPU 로 직접 만든다: tools/ema_to_ckpt.py --out 으로 이 체인 폴더에 쓴 뒤
#       ln(하드 링크, 대상이 있으면 실패 = 덮어쓰지 않음)으로 results/$S2/iter_129060_ema.pth 에 놓는다. 2단계 체인의 ema_convert 는
#       파일이 있으면 건너뛰고, 동시에 돌더라도 그쪽은 자기 .tmp → os.replace 라 같은 내용(같은 입력·같은 config)으로 바뀔 뿐 깨지지 않는다.
#       어느 경우든 CPU 로 열어 state_dict·meta.ema 를 확인하고 엄격 적재(tools/navsim/grpo/check_load.py, TEST_CFG)를 한다.
#   (d) 결정적 평가(사용자 결정 11-11): navtest 추론(run_eval → tools/test.py)마다 HIPAD_DAF_DETERMINISTIC=1(그 명령에만) +
#       --cfg-options cudnn_benchmark=False. 학습·덤프에는 넣지 않는다(체인 시작 시 HIPAD_DAF_DETERMINISTIC 를 unset).
#       정적 검사에서 결정적 확장이 실제로 import 되는지 확인.
#   (e) 엄격 적재 검사 추가: 덤프 전(2단계 EMA ↔ TEST_CFG), 각 SFT 추론 전(EMA ↔ TEST_CFG). vz0 구조(vel_dims 2) 불일치를 조용히 넘기지 않게.
#   (f) 덤프 도구 tools/mcmc_sft/dump_plan_modes_navsim.py 의 GPU 검사에 GPU1 허용(수정 2026-11-12, GPU3 동작 불변).
#   사용: GPU=1 setsid nohup bash scripts/navsim/mcmc_sft_navsim_vz0_b32_20261112.sh > results/cloud_gpu1_navsim_mcmc_sft_vz0_b32.log 2>&1 < /dev/null &
#         (CHAIN_DRYRUN=1 이면 정적 검사·대기 조건 1회 확인 뒤 끝, GPU 사용 없음)
# ---- 이하 원본(run_mcmc_sft_navsim.sh) 머리 주석 ----
# 수정(2026-11-06): 사용자 결정 "NAVSIM MCMC SFT" — 새 체인(기동하지 않음; 기동은 사용자 승인 사항, 독립 검토 2회 뒤).
#   설계 docs/mcmc_sft_navsim_plan.md. 파이프라인 stage2 → MCMC SFT → (이후) GRPO. 안전 규칙은 scripts/navsim/run_v2_teacher_e3_nuim_20261105.sh 와 같다:
#   hipad_env.sh 를 스크립트 안에서 source, set -u 아래 ${VAR:-}, 모든 실패 = 정지(die), 이 체인 표식이 없는 기존 results/·evaluation/ 폴더는
#   덮어쓰지 않음, GPU 프로세스 정리는 PID(setsid 프로세스 그룹)로만, CHAIN_DRYRUN=1 이면 정적 검사·대기 조건 1회 확인 뒤 끝(GPU 사용 없음).
#   GPU 는 3 만 쓴다(NAVSIM 전용). GPU1·GPU2 는 확인하지도 쓰지도 않는다.
#   순서:
#     0) 정적 검사: SFT config(check_sft_configs_navsim.py configs), 2단계 config max_iters = 129,060 · sft_base load_from = 그 EMA,
#        NAVSIM 채점 환경(navsim_env.sh: python·devkit·지도·openscene·navtest/navtrain metric cache), navtest info.
#     1) 대기: 2단계 EMA results/$S2/iter_129060_ema.pth 가 있고 2단계 체인 잠금(results/.${S2}_chain.lock)이 풀림(= 그 체인의 쓰기 끝),
#        CPU 로 열어 state_dict 확인 → results/.rescore_fix_applied(덤프의 rescore 전후 logit·평가 추론이 고친 rescore 를 쓰게).
#     2) 덤프(GPU3): tools/mcmc_sft/dump_plan_modes_navsim.py — navtrain 152,495 프레임, 샤드 재개 지원.
#     3) 정답 생성(CPU 16 워커, navsim env): tools/mcmc_sft/gen_mcmc_targets_navsim.py → $TARGET_DIR(진행 파일로 재개 지원).
#     4) 학습(GPU3, 순차): RUNS = "군:학습 시드" 목록. 각 25,812 micro-iter → EMA 변환 → navtest 추론(EMA) →
#        EPDMS(tools/navsim/run_navsim_eval_cpu8.sh, 워커 8). EVAL_RAW=1 이면 원 가중치도.
#   # 수정(2026-11-06): 사용자 결정 "GT-SFT 군 제거 → randc, MCMC 시드 3 개" — 기본 RUNS="mcmc:0 randc:0 base:0 mcmc:1 mcmc:2"
#     (GRPO 는 MCMC 시드 0 모델에서 시작 → 시드 0 먼저). 시드 = 학습 시드(tools/train.py --seed)만; 정답 파일은 군마다 하나(체인 난수 시드 고정
#     20261106) — nuScenes scripts/nuscenes/run_mcmc_sft_v23_20261105.sh 와 같은 방식. 폴더 이름 끝에 _s<시드>. #이전 RUNS="mcmc gt base"(시드 0 고정)
#   # 수정(2026-11-06): 검토 반영 — 덤프 재시도는 시그널 종료(rc ≥ 128) 또는 명시적 일시 오류(입출력·데이터 로더 워커 강제 종료)만. 그 밖 실패 = 정지.
#   사용: setsid nohup bash scripts/navsim/run_mcmc_sft_navsim.sh > results/cloud_gpu3_navsim_mcmc_sft.log 2>&1 < /dev/null &
#   ⚠ 실질 학습 기동은 사용자 승인 사항.
source /home1/irteam/data-vol1/hipad_env.sh || { echo "hipad_env.sh source 실패"; exit 1; }
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
set -e
GPU=${GPU:-3}   # 수정(2026-11-12): (b) 환경 변수로 GPU 선택 #이전 GPU=3 고정
case "$GPU" in 1|3) ;; *) echo "GPU=$GPU — NAVSIM 체인은 GPU1 또는 GPU3 만"; exit 1 ;; esac
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=$GPU   # #이전 3
export OMP_NUM_THREADS=8
unset HIPAD_DAF_DETERMINISTIC      # 수정(2026-11-12): (d) 학습·덤프에는 결정적 커널 스위치를 넣지 않는다(추론 명령에만 붙임)
S2_EMA_SELF_CONVERT=${S2_EMA_SELF_CONVERT:-0}   # 수정(2026-11-12): (c)
S2_CHAIN_LOG=${S2_CHAIN_LOG:-results/chain_navsim_s2_vz0_b32_g3_20261111.log}   # 수정(2026-11-12): (c) 2단계 체인 로그
EVAL_EXTRA=(cudnn_benchmark=False)   # 수정(2026-11-12): (d) tools/test.py 가 config 의 cudnn_benchmark=True 를 적용하면 출력이 실행마다 달라진다
DRY=${CHAIN_DRYRUN:-0}
RUNS=${RUNS:-"mcmc:0 randc:0 base:0 mcmc:1 mcmc:2"}  # 수정(2026-11-06): 사용자 결정 "GT-SFT 군 제거 → randc, MCMC 시드 3 개" #이전 "mcmc gt base"
EVAL_RAW=${EVAL_RAW:-0}
GEN_WORKERS=${GEN_WORKERS:-16}
C=configs/navsim/v2_teacher/stage2
SC=$C/mcmc_sft_vz0_b32   # 수정(2026-11-12): (a) #이전 $C/mcmc_sft
# 수정(2026-11-09): GT 필터 2단계(docs/navsim_gt_filter_20261109.md, 체인 scripts/navsim/run_v2_teacher_e3_nuim_gtfilt_20261109.sh)로 교체
S2=hipad_navsim_laq_v2_teacher_stage2_e3_nuim_gtfilt_vz0_b32   # 수정(2026-11-12): (a) #이전 …_stage2_e3_nuim_gtfilt
S2_CFG=$C/train_e3_nuim_gtfilt_vz0_b32.py                      # 수정(2026-11-12): (a) #이전 $C/train_e3_nuim_gtfilt.py
TEST_CFG=$C/test_e3_nuim_gtfilt_vz0_b32.py                     # 수정(2026-11-12): (a) vz0 구조 평가 짝 #이전 $C/test_e3_nuim.py
STAGE3=hipad_navsim_laq_v2_teacher_stage3_gtfilt_vz0_b32       # 수정(2026-11-12): (a) 결과 이름 머리 #이전 hipad_navsim_laq_v2_teacher_stage3
SFT_CHECK=tools/mcmc_sft/check_sft_configs_navsim_vz0_b32.py   # 수정(2026-11-12): (a) #이전 tools/mcmc_sft/check_sft_configs_navsim.py
M2=129060
MAXIT=25812
BASE_CK=results/$S2/iter_${M2}_ema.pth
S2_LOCK=results/.${S2}_chain.lock
RESCORE_MARK=results/.rescore_fix_applied
DUMP_DIR=results/mcmc_sft_navsim/dump_navtrain_s2e3nuim_gtfilt_vz0_b32_ema   # 수정(2026-11-12): (a) #이전 dump_navtrain_s2e3nuim_gtfilt_ema
TARGET_DIR=results/mcmc_sft_navsim/s2e3nuim_gtfilt_vz0_b32_ema_v1            # 수정(2026-11-12): (a) #이전 s2e3nuim_gtfilt_ema_v1
CONV_DIR=results/mcmc_sft_navsim/s2_vz0_b32_ema_convert                      # 수정(2026-11-12): (c) S2_EMA_SELF_CONVERT=1 일 때만 쓰는 변환 작업 폴더
NAVTRAIN_INFO=data/infos/navsim_20261019/navsim_navtrain.pkl
INFOS=data/infos/navsim_20261019/navsim_navtest.pkl
NAVSIM_ENV_SH=scripts/navsim/navsim_env.sh
OWN_MARK=.chain_navsim_mcmc_sft_vz0_b32   # 수정(2026-11-12): (a) #이전 .chain_navsim_mcmc_sft
PYB=$(dirname "$PY")
declare -A CFG=([mcmc]=sft_mcmc [base]=sft_base [randc]=sft_randc)  # 수정(2026-11-06): 사용자 결정 "GT-SFT 군 제거" #이전 [gt]=sft_gt 포함

exec 7>"results/.navsim_mcmc_sft_vz0_b32_g3_chain.lock"; flock -n 7 || die "이 스크립트가 이미 실행 중"   # 수정(2026-11-12): (a) #이전 results/.navsim_mcmc_sft_chain.lock
check_gpu 0
# 수정(2026-11-06): 사용자 결정 "MCMC 시드 3 개" — RUNS 항목 = 군:시드. #이전 군 이름만(mcmc|gt|base|randc)
ARMS_IN_RUNS=""
for r in $RUNS; do
    arm=${r%%:*}; sd=${r##*:}
    [ "$arm" != "$r" ] && [ -n "${CFG[$arm]:-}" ] || die "RUNS 의 '$r' — 군:시드(군 = mcmc|base|randc)"
    case "$sd" in ''|*[!0-9]*) die "RUNS 의 '$r' — 시드는 0 이상 정수" ;; esac
    ARMS_IN_RUNS="$ARMS_IN_RUNS $arm"
done
[ "$(printf '%s\n' $RUNS | sort | uniq -d)" = "" ] || die "RUNS 에 같은 군:시드 중복"
GEN_ARMS=mcmc; case " $ARMS_IN_RUNS " in *" randc "*) GEN_ARMS=mcmc,randc ;; esac

cfg_val() {
    $PY - "$1" "$2" <<'PYEOF'
import sys
from mmcv import Config
c = Config.fromfile(sys.argv[1], import_custom_modules=False)
print(eval(sys.argv[2]))
PYEOF
}

wait_until() {
    local name=$1 iv=$2; shift 2
    while : ; do
        if "$@"; then log "[대기 통과] $name"; return 0; fi
        if [ "$DRY" = 1 ]; then log "[DRYRUN] $name: 아직 준비 안 됨(실제 실행이면 ${iv}초 간격으로 대기)"; return 0; fi
        log "$name 대기 → ${iv}초 뒤 다시 확인"; sleep "$iv"
    done
}

gpu_idle() {
    local a
    a=$(nvidia-smi -i "$1" --query-compute-apps=pid --format=csv,noheader) || die "nvidia-smi 실패(GPU$1)"
    [ -z "$a" ] && return 0
    log "  GPU$1 사용 중(PID $(echo $a | tr '\n' ' '))"; return 1
}
wait_gpu_free() { wait_until "GPU$GPU 비어 있음" 600 gpu_idle $GPU; }

mark_ready() { [ -f "$1" ] || { log "  표식 없음: $1"; return 1; }; }

strict_check() {  # 수정(2026-11-12): (e) $1 config, $2 ckpt — 2단계 체인과 같은 엄격 적재 검사(CPU)
    CUDA_VISIBLE_DEVICES="" PYTHONPATH=. $PY tools/navsim/grpo/check_load.py --config "$1" --ckpt "$2" || die "엄격 적재 실패: $1 ← $2"
}

ck_opens() {  # 수정(2026-11-12): 원본 s2_ema_ready 의 CPU 열기 검사 + meta.ema 갱신 횟수 확인
    CUDA_VISIBLE_DEVICES="" $PY - "$BASE_CK" "$M2" <<'PYEOF' || { log "  $BASE_CK 를 열 수 없다(쓰는 중이거나 손상)"; return 1; }
import sys, torch
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
sd = ck.get("state_dict", ck)
assert len(sd) > 100, len(sd)
ema = ck["meta"]["ema"]
assert ema["n_updates"] > 0 and ema["source"].endswith(f"ema_iter_{sys.argv[2]}.pth"), ema
PYEOF
}

s2_train_done() {  # 수정(2026-11-12): (c) GPU≠3 — 2단계 학습 끝(체크포인트 두 개 + 2단계 체인 로그의 TRAIN DONE 줄)
    [ -f "results/$S2/iter_$M2.pth" ] && [ -f "results/$S2/ema_iter_$M2.pth" ] || { log "  2단계 체크포인트 없음: results/$S2/{iter,ema_iter}_$M2.pth"; return 1; }
    grep -qE "TRAIN DONE results/${S2}\$" "$S2_CHAIN_LOG" 2>/dev/null || { log "  $S2_CHAIN_LOG 에 'TRAIN DONE results/$S2' 줄 없음"; return 1; }
}

size_stable() {  # $1 파일 — 60초 간격 크기 불변(DRYRUN 이면 1회만)
    local a b
    a=$(stat -c %s "$1" 2>/dev/null) || return 1
    [ "$DRY" = 1 ] && return 0
    sleep 60; b=$(stat -c %s "$1" 2>/dev/null) || return 1
    [ "$a" = "$b" ] || { log "  $1 크기 변하는 중($a → $b)"; return 1; }
}

self_convert() {  # 수정(2026-11-12): (c) S2_EMA_SELF_CONVERT=1 — 변환본이 없으면 이 체인 폴더에 만든 뒤 하드 링크(덮어쓰지 않음)
    [ -f "$BASE_CK" ] && return 0
    claim_dir "$CONV_DIR"
    [ "$DRY" = 1 ] && { log "[DRYRUN] 자체 EMA 변환 생략($CONV_DIR → $BASE_CK)"; return 1; }
    log "2단계 EMA 자체 변환(CPU) results/$S2 iter $M2 → $CONV_DIR/iter_${M2}_ema.pth → (ln) $BASE_CK"
    CUDA_VISIBLE_DEVICES="" $PY tools/ema_to_ckpt.py "results/$S2" "$M2" --config "$S2_CFG" --out "$CONV_DIR/iter_${M2}_ema.pth" \
        > "$CONV_DIR/ema_to_ckpt_$(date +%m%d_%H%M%S).log" 2>&1 || die "2단계 EMA 자체 변환 실패($CONV_DIR)"
    if ln "$CONV_DIR/iter_${M2}_ema.pth" "$BASE_CK" 2>/dev/null; then log "  하드 링크 생성: $BASE_CK"
    else [ -f "$BASE_CK" ] && log "  $BASE_CK 가 그사이 생겼다(2단계 체인 변환) — 그 파일을 쓴다" || die "하드 링크 실패: $BASE_CK"; fi
}

s2_ema_ready() {  # EMA 파일 + (GPU3) 2단계 체인 잠금 풀림 / (GPU≠3) 학습 끝·변환 완료 + CPU 로 열리는지
    if [ "$GPU" = 3 ]; then   # 원본과 같음
        [ -f "$BASE_CK" ] || { log "  2단계 EMA 없음: $BASE_CK"; return 1; }
        if [ -e "$S2_LOCK" ] && ! ( exec 9<"$S2_LOCK"; flock -n 9 ); then log "  $S2_LOCK 잠김(2단계 체인 실행 중)"; return 1; fi
    else   # 수정(2026-11-12): (c) 2단계 체인이 GPU3 에서 추론하는 동안 GPU1 에서 시작 — 잠금 대신 파일·로그 조건
        s2_train_done || return 1
        if [ "$S2_EMA_SELF_CONVERT" = 1 ]; then self_convert || return 1
        else
            [ -f "$BASE_CK" ] || { log "  2단계 EMA 없음(2단계 체인이 2단계 원 가중치 추론 뒤 변환): $BASE_CK"; return 1; }
            grep -qF "[ema_to_ckpt] $BASE_CK:" "$S2_CHAIN_LOG" 2>/dev/null || { log "  $S2_CHAIN_LOG 에 변환 완료 줄 없음"; return 1; }
        fi
        size_stable "$BASE_CK" || return 1
    fi
    ck_opens
}

claim_dir() {
    local d=$1
    if [ -e "$d" ] && [ ! -f "$d/$OWN_MARK" ]; then die "$d 가 이미 있고 이 체인이 만든 폴더가 아니다(표식 $OWN_MARK 없음) — 덮어쓰지 않음"; fi
    [ "$DRY" = 1 ] && return 0
    mkdir -p "$d"; [ -f "$d/$OWN_MARK" ] || echo "$(date) $0 pid $$" > "$d/$OWN_MARK"
}

run_gpu_job() {  # $1 로그, 나머지 = 명령. setsid 로 띄우고 끝나면 그 프로세스 그룹만 정리. 반환 = 명령 rc
    local lg=$1; shift
    local TP rc=0
    setsid "$@" > "$lg" 2>&1 < /dev/null 7>&- &
    TP=$!; wait $TP || rc=$?
    kill -TERM -- -$TP 2>/dev/null || true; sleep 10; kill -KILL -- -$TP 2>/dev/null || true
    return $rc
}

dump_stage() {
    claim_dir "$DUMP_DIR"
    if [ -f "$DUMP_DIR/.dump_done" ]; then log "덤프 이미 완료 — 넘어감"; return 0; fi
    local try=0 lg drc  # 수정(2026-11-06): 검토 반영 #이전 local try=0 lg
    while : ; do
        wait_gpu_free
        lg="$DUMP_DIR/dump_try${try}_$(date +%m%d_%H%M%S).log"
        log "DUMP(GPU$GPU) $TEST_CFG $BASE_CK → $DUMP_DIR (try $try/$MAX_RETRY)"
        drc=0  # 수정(2026-11-06): 검토 반영 — rc 를 받아 재시도 판별에 쓴다
        run_gpu_job "$lg" env CUDA_VISIBLE_DEVICES=$GPU $PY tools/mcmc_sft/dump_plan_modes_navsim.py "$TEST_CFG" "$BASE_CK" \
                --out "$DUMP_DIR" --workers 8 --scenes_per_shard 500 || drc=$?   # 수정(2026-11-12): (b) CUDA_VISIBLE_DEVICES=$GPU #이전 =3
        [ "$drc" = 0 ] && break
        # 수정(2026-11-06): 검토 반영 — 결정적 검사 실패(SystemExit·RuntimeError 메시지 등)는 재시도해도 같다 → 정지.
        #   재시도 = 시그널 종료(rc ≥ 128: OOM killer·외부 kill) 또는 로그 끝의 명시적 일시 오류(입출력 오류·NAS 끊김·데이터 로더 워커 강제 종료)만.
        #   #이전: 오류 문자열(RuntimeError|SystemExit|…)이 없으면 무엇이든 재시도 — 메시지 없이 끝난 결정적 실패도 반복할 수 있었다.
        if [ "$drc" -lt 128 ] && ! tail -n 60 "$lg" | grep -qE "Input/output error|Errno 5\b|Stale file handle|Errno 116|DataLoader worker \(pid [0-9]+\) is killed"; then
            die "덤프 실패 rc=$drc — 시그널·일시 오류가 아니라 결정적 실패로 보고 정지($lg)"
        fi
        try=$((try + 1)); [ $try -gt "$MAX_RETRY" ] && die "덤프 재시도 초과($lg)"
        log "덤프 비정상 종료 rc=$drc(시그널·일시 오류) → 60초 뒤 샤드 재개"; sleep 60  # 수정(2026-11-06): 검토 반영 #이전 rc 기록 없음
    done
    grep -q "^\[완료\]" "$lg" || die "덤프 완료 줄 없음($lg)"
    touch "$DUMP_DIR/.dump_done"
}

gen_stage() {
    claim_dir "$TARGET_DIR"
    if [ -f "$TARGET_DIR/.gen_done" ]; then log "정답 생성 이미 완료 — 넘어감"; return 0; fi
    log "정답 생성(CPU $GEN_WORKERS 워커, arms=$GEN_ARMS) $DUMP_DIR → $TARGET_DIR"
    ( source $NAVSIM_ENV_SH && export PYTHONPATH=. && \
      $NAVSIM_PY tools/mcmc_sft/gen_mcmc_targets_navsim.py --dump "$DUMP_DIR" --info "$NAVTRAIN_INFO" \
          --metric_cache "$NAVSIM_EXP_ROOT/metric_cache_navtrain" --out "$TARGET_DIR" --arms "$GEN_ARMS" --workers "$GEN_WORKERS" \
    ) > "$TARGET_DIR/gen_$(date +%m%d_%H%M%S).log" 2>&1 || die "정답 생성 실패($TARGET_DIR/gen_*.log)"
    $PY - "$TARGET_DIR" "$GEN_ARMS" <<'PYEOF' || die "정답 파일 검사 실패"
import sys, json, numpy as np
d, arms = sys.argv[1], sys.argv[2].split(",")
for a in ["gt"] + arms:
    z = np.load(f"{d}/targets_{a}.npz")
    assert not bool(z["smoke"]) and len(z["token"]) == 152495 and z["gt_ego_plan_sft_2hz"].shape == (152495, 8, 2), a
st = json.load(open(f"{d}/stats.json"))
assert not st["smoke"] and st["n_run"] == st["status_counts"]["chain"], st["status_counts"]
print("정답 파일 확인:", st["status_counts"], {a: round(st[a]["accept_rate"], 3) for a in arms})
PYEOF
    touch "$TARGET_DIR/.gen_done"
}

infer_one() {  # $1 ckpt, $2 출력 폴더
    local ck=$1 out=$2
    claim_dir "$out"
    if [ ! -f "$out/.infer_done" ]; then
        strict_check "$TEST_CFG" "$ck"   # 수정(2026-11-12): (e)
        wait_gpu_free
        # 수정(2026-11-12): (d) 결정적 평가 — 이 명령에만 HIPAD_DAF_DETERMINISTIC=1, cudnn_benchmark=False #이전 run_eval "$TEST_CFG" "$ck" "$out"
        HIPAD_DAF_DETERMINISTIC=1 run_eval "$TEST_CFG" "$ck" "$out" "${EVAL_EXTRA[@]}" || die "$out 추론 실패"
        [ -f "$out/navsim_pred.pkl" ] || die "$out/navsim_pred.pkl 이 없다"
        touch "$out/.infer_done"
    fi
    if [ ! -f "$out/.epdms_done" ]; then
        log "EPDMS 채점(워커 8) → $out/epdms"
        ( source $NAVSIM_ENV_SH && bash tools/navsim/run_navsim_eval_cpu8.sh "$out/navsim_pred.pkl" "$out/epdms" "$INFOS" ) || die "$out EPDMS 채점 실패"
        touch "$out/.epdms_done"
    fi
}

train_arm() {  # $1 군, $2 학습 시드  # 수정(2026-11-06): 사용자 결정 "MCMC 시드 3 개" — 시드 인자, 폴더 이름 _s<시드> #이전 $1 군만, 이름에 시드 없음
    local arm=$1 seed=$2 cfg=$SC/${CFG[$1]}.py name=${STAGE3}_${CFG[$1]}_s$2 wd   # 수정(2026-11-12): (a) #이전 name=hipad_navsim_laq_v2_teacher_stage3_…
    wd=results/$name
    [ -f "$cfg" ] || die "config 없음: $cfg"
    claim_dir "$wd"
    log "=== 군 $arm(${CFG[$arm]}) 시드 $seed → $wd ==="  # 수정(2026-11-06): 시드 표시
    if [ -f "$wd/iter_$MAXIT.pth" ] && [ -f "$wd/ema_iter_$MAXIT.pth" ]; then log "학습 이미 완료 — 넘어감"; else
        wait_gpu_free
        run_train "$cfg" "$wd" --seed "$seed" || die "학습 실패: $wd"  # 수정(2026-11-06): 사용자 결정 "MCMC 시드 3 개" — run_train 의 --seed 0 뒤에 붙여 덮어씀(argparse 마지막 값; nuScenes 체인과 같은 방식) #이전 시드 인자 없음(0)
        [ -f "$wd/iter_$MAXIT.pth" ] && [ -f "$wd/ema_iter_$MAXIT.pth" ] || die "$wd: iter_$MAXIT.pth / ema_iter_$MAXIT.pth 없음"
    fi
    [ -f "$wd/iter_${MAXIT}_ema.pth" ] || CUDA_VISIBLE_DEVICES="" $PY tools/ema_to_ckpt.py "$wd" $MAXIT --config "$cfg" || die "$arm EMA 변환 실패"
    [ -f "$wd/iter_${MAXIT}_ema.pth" ] || die "$wd/iter_${MAXIT}_ema.pth 없음"
    infer_one "$wd/iter_${MAXIT}_ema.pth" "evaluation/${name}_ema"
    [ "$EVAL_RAW" = 1 ] && infer_one "$wd/iter_$MAXIT.pth" "evaluation/$name"
    log "군 $arm 시드 $seed 완료: evaluation/${name}_ema/epdms"  # 수정(2026-11-06): 시드 표시
}

# ---------------------------------------------------------------- 0) 정적 검사
log "=== NAVSIM MCMC SFT 체인(vz0_b32 2단계 기반) 시작 (GPU$GPU, RUNS=\"$RUNS\", GEN_ARMS=$GEN_ARMS, S2_EMA_SELF_CONVERT=$S2_EMA_SELF_CONVERT, DRYRUN=$DRY) ==="
PYTHONPATH=. $PY $SFT_CHECK configs > /dev/null || die "SFT config 검사 실패($SFT_CHECK configs)"   # 수정(2026-11-12): (a)
[ "$(cfg_val $S2_CFG 'c.runner.max_iters')" = "$M2" ] || die "2단계 config max_iters != $M2"
# 수정(2026-11-12): (a) 평가 config 가 vz0 구조인지, (d) 결정적 확장이 스위치로 실제 import 되는지(CPU)
[ "$(cfg_val $TEST_CFG '(c.model.head.onedecoder_head.det_refine_layer.vz_mode, c.model.head.onedecoder_head.det_anchor_encoder.vel_dims)')" = "('zero', 2)" ] \
    || die "$TEST_CFG 가 vz0 구조(vz_mode zero, vel_dims 2)가 아니다"
HIPAD_DAF_DETERMINISTIC=1 CUDA_VISIBLE_DEVICES="" PYTHONPATH=. $PY - <<'PYEOF' > /dev/null 2>&1 || die "결정적 커널 스위치 확인 실패(mmdet3d_plugin/ops/daf_det)"
import os, sys
from mmdet3d_plugin.ops import deformable_aggregation as D
assert os.environ.get("HIPAD_DAF_DETERMINISTIC") == "1"
D._daf_det_forward()
assert any("daf_det" in m for m in sys.modules)
PYEOF
log "결정적 커널 확장 import 확인, 추론 추가 옵션: HIPAD_DAF_DETERMINISTIC=1 --cfg-options ${EVAL_EXTRA[*]}"
for r in $(printf '%s\n' $ARMS_IN_RUNS | sort -u); do  # 수정(2026-11-06): RUNS 의 군(시드 제외)마다 #이전 for r in $RUNS
    lf=$(cfg_val $SC/${CFG[$r]}.py "c.load_from") || die "config 읽기 실패: ${CFG[$r]}"
    [ "${lf#./}" = "$BASE_CK" ] || die "${CFG[$r]}.py load_from($lf) != $BASE_CK"
    [ "$(cfg_val $SC/${CFG[$r]}.py 'c.runner.max_iters')" = "$MAXIT" ] || die "${CFG[$r]}.py max_iters != $MAXIT"
    if [ "$r" != base ]; then
        tf=$(cfg_val $SC/${CFG[$r]}.py "c.data.train.plan_sft_target_file")
        [ "$tf" = "$TARGET_DIR/targets_$r.npz" ] || die "${CFG[$r]}.py 정답 경로 $tf != $TARGET_DIR/targets_$r.npz"
    fi
done
( source $NAVSIM_ENV_SH
  [ -x "${NAVSIM_PY:-}" ] && [ -d "${NAVSIM_DEVKIT_ROOT:-}" ] && [ -d "${NUPLAN_MAPS_ROOT:-}" ] && [ -d "${OPENSCENE_DATA_ROOT:-}" ] \
      && ls "${NAVSIM_METRIC_CACHE:-/nonexistent}"/metadata/*.csv >/dev/null 2>&1 \
      && ls "$NAVSIM_EXP_ROOT/metric_cache_navtrain"/metadata/*.csv >/dev/null 2>&1 ) || die "NAVSIM 채점 환경 확인 실패($NAVSIM_ENV_SH)"
[ -f "$INFOS" ] && [ -f "$NAVTRAIN_INFO" ] || die "info 없음: $INFOS / $NAVTRAIN_INFO"
for r in $RUNS; do
    a_=${r%%:*}; s_=${r##*:}  # 수정(2026-11-06): 군:시드 #이전 군만
    for d in results/${STAGE3}_${CFG[$a_]}_s$s_ evaluation/${STAGE3}_${CFG[$a_]}_s${s_}_ema; do   # 수정(2026-11-12): (a)
        if [ -e "$d" ] && [ ! -f "$d/$OWN_MARK" ]; then die "$d 가 이미 있고 이 체인이 만든 폴더가 아니다 — 덮어쓰지 않음"; fi
    done
done
for d in "$DUMP_DIR" "$TARGET_DIR" "$CONV_DIR"; do   # 수정(2026-11-12): (c) CONV_DIR 추가
    if [ -e "$d" ] && [ ! -f "$d/$OWN_MARK" ]; then die "$d 가 이미 있고 이 체인이 만든 폴더가 아니다 — 덮어쓰지 않음"; fi
done

# ---------------------------------------------------------------- 1) 대기
wait_until "NAVSIM 2단계 EMA $BASE_CK + (GPU3) 2단계 체인 종료 / (GPU≠3) 학습 끝·변환 완료" 1800 s2_ema_ready   # 수정(2026-11-12): (c)
wait_until "rescore 표식 $RESCORE_MARK" 600 mark_ready "$RESCORE_MARK"
wait_until "GPU$GPU 비어 있음" 600 gpu_idle $GPU
if [ "$DRY" = 1 ]; then log "=== DRYRUN 끝: 덤프·생성·학습 없이 종료 ==="; exit 0; fi
[ -f "$BASE_CK" ] || die "2단계 EMA 없음: $BASE_CK"
strict_check "$TEST_CFG" "$BASE_CK"   # 수정(2026-11-12): (e) 덤프 전 2단계 EMA ↔ vz0 평가 config 엄격 적재

# ---------------------------------------------------------------- 2)–4)
# 수정(2026-11-12): GPU3 사본 — 덤프·생성은 원 체인(GPU1)이 한다. 완료 표식만 기다린 뒤 dump_stage/gen_stage 는 "이미 완료"로 넘어간다.
wait_until "원 체인의 정답 생성 완료 $TARGET_DIR/.gen_done" 1800 mark_ready "$TARGET_DIR/.gen_done"
[ -f "$DUMP_DIR/.dump_done" ] || die "정답 생성은 끝났는데 덤프 완료 표식이 없다: $DUMP_DIR/.dump_done"
dump_stage
gen_stage
for r in $RUNS; do train_arm "${r%%:*}" "${r##*:}"; done  # 수정(2026-11-06): 군:시드 #이전 train_arm "$r"
log "=== 완료: $(for r in $RUNS; do printf "evaluation/${STAGE3}_%s_s%s_ema/epdms " "${CFG[${r%%:*}]}" "${r##*:}"; done) ==="
