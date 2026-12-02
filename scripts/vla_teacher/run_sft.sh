#!/bin/bash
# 수정(2026-10-15): 교사 VLM ② LoRA SFT — 학습 → 병합 → val 평가(+선택: layer-18 교사 캐시) 드라이버.
#   GPU1 전용(GPU0 이 CUDA_VISIBLE_DEVICES 에 있으면 거부 — common.sh check_gpu 와 각 파이썬 스크립트 양쪽에서 검사).
#   출력·로그: results/vla_teacher/<RUN>/ (logs/ 아래 단계별 로그).
#   정밀도는 사용자 확인 사항이라 기본값이 없다: DTYPE=bf16 | fp32 를 반드시 지정.
#
#   사용(저장소 루트에서):
#     DTYPE=bf16 EPOCHS=2 bash scripts/vla_teacher/run_sft.sh
#   주요 환경변수(기본):
#     RUN(teacher_sft_<DTYPE>_<TARGETS>_e<EPOCHS>)  EPOCHS(2)  BATCH(8)  ACCUM(2)  LR(2e-4)  TARGETS(attn_mlp)
#     DROP_CMD_P(0)  DROP_EGO_P(0)  SYSTEM(qwen_default)  ROPE(mrope)  DATA_DIR(자동: v2 → v1)  SPECIAL_TOKENS(자동)
#     MIN_FREE_GB(60)  EVAL_MODES(full,text_only)  EVAL_BATCH(16)  EXTRACT_CACHE(0)  STAGES(train,merge,eval)
set -u
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"     # cd 저장소 루트, OPENBLAS_CORETYPE=SkylakeX, CUDA_VISIBLE_DEVICES 기본 1, PY

: "${DTYPE:?DTYPE=bf16|fp32 를 지정할 것(사용자 확인 필요 항목 — 기본값 없음)}"
case "$DTYPE" in bf16|fp32) ;; *) die "DTYPE=$DTYPE (bf16|fp32 만)";; esac
EPOCHS=${EPOCHS:-2}; BATCH=${BATCH:-8}; ACCUM=${ACCUM:-2}; LR=${LR:-2e-4}; TARGETS=${TARGETS:-attn_mlp}
DROP_CMD_P=${DROP_CMD_P:-0}; DROP_EGO_P=${DROP_EGO_P:-0}; SYSTEM=${SYSTEM:-qwen_default}; ROPE=${ROPE:-mrope}
MIN_FREE_GB=${MIN_FREE_GB:-60}; EVAL_MODES=${EVAL_MODES:-full,text_only}; EVAL_BATCH=${EVAL_BATCH:-16}
EXTRACT_CACHE=${EXTRACT_CACHE:-0}; STAGES=${STAGES:-train,merge,eval}
RUN=${RUN:-teacher_sft_${DTYPE}_${TARGETS}_e${EPOCHS}}
OUT=results/vla_teacher/$RUN
LOGS=$OUT/logs
mkdir -p "$LOGS"
export TOKENIZERS_PARALLELISM=false

check_gpu "$MIN_FREE_GB"
exec 9>"$OUT/.run.lock"; flock -n 9 || die "$OUT 에 대한 실행이 이미 있다."

EXTRA=()
[ -n "${DATA_DIR:-}" ] && EXTRA+=(--data_dir "$DATA_DIR")
[ -n "${SPECIAL_TOKENS:-}" ] && EXTRA+=(--special_tokens "$SPECIAL_TOKENS")

has_stage() { case ",$STAGES," in *,"$1",*) return 0;; esac; return 1; }

if has_stage train; then
    try=0
    while : ; do
        RES=(); [ -f "$OUT/latest/trainer_state.pt" ] && RES=(--resume)
        log "TRAIN $RUN (try $try/$MAX_RETRY, resume=${RES[*]:-none})"
        $PY tools/vla_teacher/train_sft.py --out "$OUT" --dtype "$DTYPE" --epochs "$EPOCHS" --batch "$BATCH" \
            --accum "$ACCUM" --lr "$LR" --lora_targets "$TARGETS" --drop_cmd_p "$DROP_CMD_P" --drop_ego_p "$DROP_EGO_P" \
            --system "$SYSTEM" --rope "$ROPE" "${EXTRA[@]}" "${RES[@]}" 2>&1 | tee -a "$LOGS/train.log"
        rc=${PIPESTATUS[0]}
        [ $rc -eq 0 ] && break
        # 비유한 손실/기울기(FloatingPointError)는 재시도하지 않는다 — 원인 진단 대상(근본수정 원칙).
        grep -q "FloatingPointError" <(tail -n 50 "$LOGS/train.log") && die "비유한 손실/기울기 — 재시도하지 않음. 로그: $LOGS/train.log"
        try=$((try + 1)); [ $try -gt "$MAX_RETRY" ] && die "학습 재시도 초과 rc=$rc"
        log "학습 비정상 종료 rc=$rc → 30초 후 latest 에서 재개"; sleep 30
    done
fi

if has_stage merge; then
    [ -d "$OUT/best" ] || die "$OUT/best 없음(hold-out 선택 체크포인트)"
    log "MERGE $OUT/best → $OUT/merged"
    $PY tools/vla_teacher/merge_teacher_lora.py --adapter "$OUT/best" --out "$OUT/merged" --dtype bf16 --device cpu \
        2>&1 | tee "$LOGS/merge.log"
    [ ${PIPESTATUS[0]} -eq 0 ] || die "병합 실패"
fi

if has_stage eval; then
    log "EVAL(val) modes=$EVAL_MODES → $OUT/eval_val"
    $PY tools/vla_teacher/eval_teacher.py --model "$OUT/merged" --out "$OUT/eval_val" --modes "$EVAL_MODES" \
        --batch "$EVAL_BATCH" 2>&1 | tee "$LOGS/eval_val.log"
    [ ${PIPESTATUS[0]} -eq 0 ] || die "평가 실패"
fi

if [ "$EXTRACT_CACHE" = "1" ]; then
    log "CACHE layer-18 → data/nuscenes/qwen_teacher_l18 (prompt=cache)"
    $PY tools/vla_teacher/extract_teacher_cache.py --model "$OUT/merged" --out_dir data/nuscenes/qwen_teacher_l18 \
        2>&1 | tee "$LOGS/cache.log"
    [ ${PIPESTATUS[0]} -eq 0 ] || die "캐시 추출 실패"
fi
log "완료: $OUT"
