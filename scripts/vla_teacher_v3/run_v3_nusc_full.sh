#!/bin/bash
# 수정(2026-12-01): 교사 재생성 v3 nuScenes 본 경로(관문 PASS 뒤에만) — ⑤ fold B SFT + 병합 → ⑥ 전 표본 캐시(교사 A·B × main·far).
#   원본 실행 금지 — 사용자 승인 뒤 사본으로(run_v3_nusc_gate.sh 머리말 참조). 출력 캐시 data/nuscenes/laq_cache_v3(v2 캐시 무수정).
#   환경: NEED_GB(60) TEACHERS("A B") STAGES(sft,merge,cache)
set -u
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
NEED_GB=${NEED_GB:-60}; TEACHERS=${TEACHERS:-"A B"}; STAGES=${STAGES:-sft,merge,cache}
RES=results/teacher_regen_v3_20261201; DATA=data/vla_teacher/v3
[ -f "$RES/GATE_PASS" ] || die "관문 PASS 표시($RES/GATE_PASS) 없음 — 사전 등록상 본 경로 금지"
has() { case ",$STAGES," in *,"$1",*) return 0;; esac; return 1; }
stop_check() { [ -f "$RES/STOP" ] && die "STOP 파일 — $1 앞에서 멈춤"; }
wait_free() {
    while : ; do
        local free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "${CUDA_VISIBLE_DEVICES%%,*}" | head -1)
        [ "$free" -ge $((NEED_GB * 1024)) ] && return 0
        log "여유 ${free}MiB < ${NEED_GB}GB — 10분 대기"; sleep 600
    done
}
export TOKENIZERS_PARALLELISM=false
SFTB=results/vla_teacher/v3_sft_foldB; MB=results/vla_teacher/v3_merged_foldB
if has sft && [ ! -f "$SFTB/.done" ]; then
    stop_check "SFT B"; wait_free; mkdir -p "$SFTB/logs"
    R=(); [ -f "$SFTB/latest/trainer_state.pt" ] && R=(--resume)
    $PY tools/vla_teacher_v3/sft_v3.py --fold B --data_dir "$DATA" --base /home1/irteam/data-vol1/src/HiP-AD/results/vla_teacher/merged_foldB_qa \
        --out "$SFTB" --dtype fp32 --epochs 1 --batch 8 --accum 2 --lr 2e-4 --lora_targets attn_mlp --max_answer_tokens 1100 \
        --max_vram_gb 110 "${R[@]}" 2>&1 | tee -a "$SFTB/logs/train.log"
    [ ${PIPESTATUS[0]} -eq 0 ] || die "SFT B 실패"; touch "$SFTB/.done"
fi
if has merge && [ ! -f "$MB/teacher_meta.json" ]; then
    CUDA_VISIBLE_DEVICES= $PY tools/vla_teacher_v3/merge_v3.py --adapter "$SFTB/best" --out "$MB" --dtype bf16 || die "병합 B 실패"
fi
if has cache; then
    for T in $TEACHERS; do
        for q in main far; do
            stop_check "cache $T $q"; wait_free
            log "⑥ 캐시 teacher_$T $q"
            $PY tools/vla_teacher_v3/extract_teacher_cache_v3.py --teacher "$T" --model results/vla_teacher/v3_merged_fold$T \
                --qtype "$q" --data_dir "$DATA" --batch 16 2>&1 | tee -a "$RES/cache_${T}_${q}.log"
            [ ${PIPESTATUS[0]} -eq 0 ] || die "캐시 실패 $T $q (재실행 시 색인에 있는 표본은 건너뛰고 이어감)"
        done
    done
fi
