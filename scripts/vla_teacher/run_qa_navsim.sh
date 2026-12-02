#!/bin/bash
# 수정(2026-10-29): 사용자 지시 "B2D·NAVSIM 교사 학습→캐시까지 미리 만든다" — NAVSIM 교사 ① QA 전체 학습(fp32 엄격, 시각 인코더 포함, 1 에폭).
#   nuScenes(results/vla_teacher/run_qa_full_2fold.sh)와 같은 설정에 NAVSIM 전방 3캠·화소 128·28·28 만 다르다. GPU3(NAVSIM 전용).
#   사용: CUDA_VISIBLE_DEVICES=3 bash scripts/vla_teacher/run_qa_navsim.sh <A|B>   출력 results/vla_teacher/navsim_qa_full_fold<F>
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
F=${1:?fold A|B}
N=/home1/irteam/data-vol1/dl/navsim_v2/teacher/navsim
OUT=results/vla_teacher/navsim_qa_full_fold$F
RES=(); [ -d "$OUT/latest" ] && RES=(--resume)
log "NAVSIM QA fold $F 시작 → $OUT ${RES[*]:-}"
$PY tools/vla_teacher/train_qa_full.py --fold "$F" --qa_dir "$N" --fold_file "$N/fold_split_navsim.json" --num_cams 3 --pixels 100352 \
    --out "$OUT" --train_vision --max_vram_gb 60 --drop_trainer_state_on_finish "${RES[@]}" || die "NAVSIM QA fold $F 실패"
log "NAVSIM QA fold $F 완료"
