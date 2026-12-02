#!/bin/bash
# 수정(2026-12-02): 교사 재생성 v3 시작점 (나) 본 경로(관문 PASS 뒤에만) — ⑤ fold B: QA(이미 run_v3r_qa_fold.sh 로 끝났으면 건너뜀)
#   → SFT v3(base = qa_full_v3r_foldB/best, run_v3r_nusc_gate.sh 와 같은 레시피) → 병합 fp32 → ⑥ 전 표본 캐시(교사 A·B × main·far).
#   원본 실행 금지 — 사용자 승인 뒤 사본으로(run_v3r_nusc_gate.sh 머리말 참조). 출력 캐시 data/nuscenes/laq_cache_v3r(v2·v3 캐시 무접촉).
#   사용: setsid nohup bash /tmp/run_v3r_full_*.sh <GPU> > results/teacher_regen_v3_20261201/run_v3r_full.log 2>&1 &
#   환경: NEED_GB(60) TEACHERS("A B") STAGES(qa,sft,merge,cache) EPOCHS(2)
set -u
GPU=${1:?GPU 번호}
export CUDA_VISIBLE_DEVICES=$GPU
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common.sh"
[ -n "${LD_LIBRARY_PATH:-}" ] || source /home1/irteam/data-vol1/hipad_env.sh
check_gpu 0
NEED_GB=${NEED_GB:-60}; TEACHERS=${TEACHERS:-"A B"}; STAGES=${STAGES:-qa,sft,merge,cache}; EPOCHS=${EPOCHS:-2}
RES=results/teacher_regen_v3_20261201; DATA=data/vla_teacher/v3
CACHE_ROOT=/home1/irteam/data-vol1/src/HiP-AD/data/nuscenes/laq_cache_v3r
[ -f "$RES/GATE_PASS_v3r" ] || die "관문 PASS 표시($RES/GATE_PASS_v3r) 없음 — 사전 등록상 본 경로 금지"
has() { case ",$STAGES," in *,"$1",*) return 0;; esac; return 1; }
stop_check() { [ -f "$RES/STOP_v3r" ] && die "STOP_v3r 파일 — $1 앞에서 멈춤"; }
wait_free() {
    local free
    while : ; do
        stop_check "대기 중"
        free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$GPU" | head -1)
        [ "$free" -ge $((NEED_GB * 1024)) ] && return 0
        log "여유 ${free}MiB < ${NEED_GB}GB — 10분 대기"; sleep 600
    done
}
export TOKENIZERS_PARALLELISM=false
exec 9>"$RES/.full_v3r.lock"; flock -n 9 || die "v3r 본 경로가 이미 실행 중"
QAB=results/vla_teacher/qa_full_v3r_foldB; SFTB=results/vla_teacher/v3r_sft_foldB; MB=results/vla_teacher/v3r_merged_foldB
if has qa && [ ! -f "$QAB/.done" ]; then
    stop_check "QA B"
    NEED_GB=$NEED_GB bash "$HERE/run_v3r_qa_fold.sh" "$GPU" B || die "QA fold B 실패(다른 프로세스가 실행 중이면 끝난 뒤 다시)"
fi
if has sft && [ ! -f "$SFTB/.done" ]; then
    [ -f "$QAB/.done" ] && [ -f "$QAB/best/qa_meta.json" ] || die "QA fold B 미완료"
    stop_check "SFT B"; wait_free; mkdir -p "$SFTB/logs"
    R=(); [ -f "$SFTB/latest/trainer_state.pt" ] && R=(--resume)
    $PY tools/vla_teacher_v3/sft_v3.py --fold B --data_dir "$DATA" --base "$QAB/best" --out "$SFTB" --dtype fp32 \
        --epochs "$EPOCHS" --batch 8 --accum 2 --lr 2e-4 --lora_r 16 --lora_alpha 32 --lora_targets attn_mlp \
        --holdout_every 400 --save_every 200 --max_answer_tokens 1100 --max_vram_gb 110 \
        "${R[@]}" 2>&1 | tee -a "$SFTB/logs/train.log"
    [ ${PIPESTATUS[0]} -eq 0 ] || die "SFT B 실패"; touch "$SFTB/.done"
fi
if has merge && [ ! -f "$MB/teacher_meta.json" ]; then
    CUDA_VISIBLE_DEVICES= $PY tools/vla_teacher_v3/merge_v3.py --adapter "$SFTB/best" --out "$MB" --dtype fp32 || die "병합 B 실패"
fi
if has cache; then
    for T in $TEACHERS; do
        for q in main far; do
            stop_check "cache $T $q"; wait_free
            log "⑥ 캐시 teacher_$T $q"
            $PY tools/vla_teacher_v3/extract_teacher_cache_v3.py --teacher "$T" --model results/vla_teacher/v3r_merged_fold$T \
                --qtype "$q" --data_dir "$DATA" --out_root "$CACHE_ROOT" --batch 16 2>&1 | tee -a "$RES/cache_v3r_${T}_${q}.log"
            [ ${PIPESTATUS[0]} -eq 0 ] || die "캐시 실패 $T $q (재실행 시 색인에 있는 표본은 건너뛰고 이어감)"
        done
    done
fi
