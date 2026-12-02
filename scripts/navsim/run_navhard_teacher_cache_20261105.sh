#!/bin/bash
# 수정(2026-11-05): 사용자 결정 — navhard 교사 캐시를 현 NAVSIM 교사 캐시 체인이 끝난 직후, NAVSIM 학생 1단계 전에 GPU3 에서 생성.
#   (평가 전용 캐시 — navhard 로 학습하지 않는다.) 새 파일.
#   0) 대기: results/vla_teacher/navsim_teacher_chain.log 의 마지막 체인 줄이 "===== NAVSIM 교사 체인 완료" 이고
#            extract_teacher_cache_navsim.py 프로세스가 없을 때까지(체인이 "[중단]" 이면 중단). 이어서 GPU3 계산 프로세스 0 개 대기.
#   1) 복사(CPU): navtest 캐시에 이미 있는 1단계 원본 1,066 프레임을 data/navsim/laq_cache 에서 복사(sha256 대조, 교사·part 일치 검사).
#   2) --dry(CPU): 교사 A·B 체인·출처·배정·누설 검사.
#   3) 생성(GPU3): 나머지 13,714(원본 59 + 합성 13,655) — 교사 A·B × 2 샤드 = 4 프로세스, 배치 16. 하나라도 실패하면 나머지 종료 후 중단.
#   4) --verify(CPU): 색인·파일 14,780 전부 + 복사본 sha256 + _meta 고정 설정·교사 체크포인트 sha == navtest 캐시.
#   5) 완료 표시: data/navsim/laq_cache_navhard/_DONE (다른 체인이 이 파일을 기다린다).
#   사용: setsid nohup bash scripts/navsim/run_navhard_teacher_cache_20261105.sh > results/vla_teacher/navhard_teacher_cache_20261105.log 2>&1 &
#   DRY=1: 0) 대기 없이 현재 상태 확인 + 2) --dry 만 하고 끝낸다(복사·생성·완료 표시 없음).
set -uo pipefail
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source /home1/irteam/data-vol1/hipad_env.sh
export OPENBLAS_CORETYPE=SkylakeX
PY=/home1/irteam/data-vol1/anaconda3/envs/hipad_bw/bin/python
GPU=3
MAIN=/home1/irteam/data-vol1/src/HiP-AD/data/navsim/laq_cache
OUT=/home1/irteam/data-vol1/src/HiP-AD/data/navsim/laq_cache_navhard
CHAIN_LOG=results/vla_teacher/navsim_teacher_chain.log
LOGD=results/vla_teacher/navhard_cache_20261105
X=tools/navsim/extract_teacher_cache_navhard.py
log() { echo "[$(date '+%F %T')] $*"; }
die() { log "[중단] $*"; exit 1; }
mkdir -p "$LOGD"
exec 8>"results/.navhard_teacher_cache_20261105.lock"
flock -n 8 || die "이 스크립트가 이미 실행 중"
[ -f "$OUT/_DONE" ] && { log "이미 완료: $OUT/_DONE"; exit 0; }
[ -f data/infos/navsim_navhard_20261105/teacher_inputs_navhard.jsonl ] || die "입력 레코드 없음"

chain_state() {  # 마지막 체인 단계 줄(완료/중단)
    grep -E "^\[[^]]+\] (=====|\[중단\])" "$CHAIN_LOG" 2>/dev/null | tail -1
}
main_running() { pgrep -f "extract_teacher_cache_navsim\.py" >/dev/null; }

if [ "${DRY:-0}" = 1 ]; then
    log "DRY: 체인 상태 = '$(chain_state)', 실행 중 navtest 캐시 프로세스 $(pgrep -fc 'extract_teacher_cache_navsim\.py')"
    for T in A B; do
        CUDA_VISIBLE_DEVICES="" $PY $X --dry --teacher $T --model results/vla_teacher/navsim_merged_fold${T}_qa --out_root "$OUT" \
            > "$LOGD/dry_$T.out" 2>&1 || die "dry $T 실패 — $LOGD/dry_$T.out"
        log "DRY $T: $(grep -E '"samples"|DRY OK' "$LOGD/dry_$T.out" | tr -d '\n ')"
    done
    exit 0
fi

# 0) 대기
while : ; do
    st=$(chain_state)
    case "$st" in
        *"===== NAVSIM 교사 체인 완료"*)
            if main_running; then log "체인 완료 줄은 있으나 extract_teacher_cache_navsim.py 실행 중 → 5분 뒤"; sleep 300; continue; fi
            log "NAVSIM 교사 체인 완료 확인: $st"; break ;;
        *"[중단]"*) die "NAVSIM 교사 체인이 중단돼 있다: $st" ;;
    esac
    log "NAVSIM 교사 체인 대기(마지막: ${st:-없음}) → 30분 뒤"; sleep 1800
done
[ -d "$MAIN/_index" ] || die "$MAIN/_index 없음"
while : ; do
    n=$(nvidia-smi -i $GPU --query-compute-apps=pid --format=csv,noheader) || die "nvidia-smi 실패"
    [ -z "$n" ] && break
    log "GPU$GPU 사용 중(PID $(echo $n | tr '\n' ' ')) → 10분 뒤"; sleep 600
done

# 1) 복사
log "1) navtest 캐시 복사 시작"
CUDA_VISIBLE_DEVICES="" $PY $X --copy_from "$MAIN" --out_root "$OUT" > "$LOGD/copy.out" 2>&1 || die "복사 실패 — $LOGD/copy.out"
log "1) 복사 완료: $(tr -d '\n ' < "$LOGD/copy.out" | tail -c 200)"

# 2) dry
for T in A B; do
    CUDA_VISIBLE_DEVICES="" $PY $X --dry --teacher $T --model results/vla_teacher/navsim_merged_fold${T}_qa --out_root "$OUT" \
        > "$LOGD/dry_$T.out" 2>&1 || die "dry $T 실패 — $LOGD/dry_$T.out"
    log "2) dry $T: $(grep -E '"samples"' "$LOGD/dry_$T.out" | tr -d ' ')"
done

# 3) 생성
log "3) 생성 시작(GPU$GPU, 교사 A·B × 2 샤드)"
declare -A PIDS
for T in A B; do for S in 0 1; do
    CUDA_VISIBLE_DEVICES=$GPU $PY $X --teacher $T --model results/vla_teacher/navsim_merged_fold${T}_qa \
        --out_root "$OUT" --batch 16 --shard $S --num_shards 2 > "$LOGD/gen_${T}_s${S}.log" 2>&1 &
    PIDS[$!]="${T}_s${S}"
    log "  teacher_$T 샤드 $S PID $! → $LOGD/gen_${T}_s${S}.log"
done; done
left=${#PIDS[@]}
while [ $left -gt 0 ]; do
    wait -n -p done_pid; rc=$?
    name=${PIDS[$done_pid]:-?}
    if [ $rc -ne 0 ]; then
        for p in "${!PIDS[@]}"; do [ "$p" != "$done_pid" ] && kill "$p" 2>/dev/null; done
        die "생성 $name (PID $done_pid) rc=$rc — 나머지 종료. 로그 $LOGD/gen_$name.log (재실행하면 완료분은 건너뛴다)"
    fi
    log "  생성 $name 완료: $(grep '^DONE' "$LOGD/gen_$name.log" | cut -c1-200)"
    unset "PIDS[$done_pid]"; left=$((left - 1))
done

# 4) verify
CUDA_VISIBLE_DEVICES="" $PY $X --verify --out_root "$OUT" > "$LOGD/verify.out" 2>&1 || die "verify 실패 — $LOGD/verify.out"
log "4) verify OK: $(tr -d '\n ' < "$LOGD/verify.out" | cut -c1-400)"

# 5) 완료 표시
{ echo "done $(date '+%F %T')"; cat "$LOGD/verify.out"; } > "$OUT/_DONE.tmp" && mv "$OUT/_DONE.tmp" "$OUT/_DONE"
log "===== navhard 교사 캐시 완료 → $OUT/_DONE"
