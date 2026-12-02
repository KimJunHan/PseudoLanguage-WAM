#!/bin/bash
# 수정(2026-12-01): 교사 재생성 v3 nuScenes 관문 경로 — ① fold A SFT(v2 병합 교사 따뜻한 시작, 1 에폭) → ② 병합(CPU)
#   → ③ E 2,000 관문 생성(Q1 real, Q2 real/lowres/shuffle — 문장만) → ④ 판정(CPU). 설계·사전 등록 docs/teacher_regen_v3_20261201.md.
#   ⚠ 원본은 실행하지 않는다(실행 중 스크립트 편집 금지 규칙) — 사용자 승인 뒤 사본으로:
#     cp scripts/vla_teacher_v3/run_v3_nusc_gate.sh /tmp/run_v3_gate_$(date +%m%d%H%M).sh
#     CUDA_VISIBLE_DEVICES=<GPU> setsid nohup bash /tmp/run_v3_gate_*.sh > results/teacher_regen_v3_20261201/run_gate.log 2>&1 &
#   GPU 배정: nuScenes 교사 = GPU1(기본) 또는 공용 GPU0(HIPAD_ALLOW_GPU0=1). 다른 데이터셋 GPU 는 사용자 확인 없이 쓰지 않는다.
#   멈추기: touch results/teacher_regen_v3_20261201/STOP (단계 경계에서 멈춤). 재실행 시 끝난 단계는 건너뛰고 SFT 는 latest 에서 재개.
#   환경: NEED_GB(60) MAX_WAIT_H(48) STAGES(sft,merge,gen,judge)
set -u
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"     # 저장소 루트로 cd, PY, check_gpu, log, die
NEED_GB=${NEED_GB:-60}; MAX_WAIT_H=${MAX_WAIT_H:-48}; STAGES=${STAGES:-sft,merge,gen,judge}
V2A=/home1/irteam/data-vol1/src/HiP-AD/results/vla_teacher/merged_foldA_qa
DATA=data/vla_teacher/v3
RES=results/teacher_regen_v3_20261201
SFT=results/vla_teacher/v3_sft_foldA          # 새 폴더(기존 sft_fold* 와 겹치지 않음)
MERGED=results/vla_teacher/v3_merged_foldA
GATE_ROOT=/home1/irteam/data-vol1/src/HiP-AD/data/nuscenes/laq_cache_v3_gate
E_FILE=results/teacher_geom_accuracy_20261201/sets.json
export TOKENIZERS_PARALLELISM=false
mkdir -p "$RES" "$SFT/logs"
has() { case ",$STAGES," in *,"$1",*) return 0;; esac; return 1; }
stop_check() { [ -f "$RES/STOP" ] && die "STOP 파일 — $1 앞에서 멈춤"; }
wait_free() {   # 여유 메모리 대기(다른 학습이 같은 GPU 를 쓰는 중이면 기다린다 — 빼앗지 않음)
    local t0=$(date +%s)
    while : ; do
        local free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "${CUDA_VISIBLE_DEVICES%%,*}" | head -1)
        [ "$free" -ge $((NEED_GB * 1024)) ] && return 0
        [ $(( $(date +%s) - t0 )) -gt $((MAX_WAIT_H * 3600)) ] && die "여유 메모리 ${NEED_GB}GB 대기 ${MAX_WAIT_H}h 초과"
        log "GPU ${CUDA_VISIBLE_DEVICES} 여유 ${free}MiB < ${NEED_GB}GB — 10분 대기"; sleep 600
    done
}
[ -f "$DATA/stats_train.json" ] && [ -f "$DATA/teacher_far_train.jsonl" ] || die "$DATA 정답 없음 — 먼저 gen_teacher_gt_v3.py(CPU)"
exec 9>"$RES/.gate.lock"; flock -n 9 || die "관문 경로가 이미 실행 중"

if has sft && [ ! -f "$SFT/.done" ]; then
    stop_check SFT; wait_free
    R=(); [ -f "$SFT/latest/trainer_state.pt" ] && R=(--resume)
    log "① SFT v3 fold A (warm start $V2A) ${R[*]:-}"
    $PY tools/vla_teacher_v3/sft_v3.py --fold A --data_dir "$DATA" --base "$V2A" --out "$SFT" --dtype fp32 \
        --epochs 1 --batch 8 --accum 2 --lr 2e-4 --lora_targets attn_mlp --max_answer_tokens 1100 --max_vram_gb 110 \
        "${R[@]}" 2>&1 | tee -a "$SFT/logs/train.log"
    [ ${PIPESTATUS[0]} -eq 0 ] || die "SFT 실패(비유한 값이면 원인 진단 — 재시도·건너뛰기 금지). 로그 $SFT/logs/train.log"
    touch "$SFT/.done"
fi
if has merge && [ ! -f "$MERGED/teacher_meta.json" ]; then
    stop_check merge
    log "② 병합 $SFT/best → $MERGED (CPU)"
    CUDA_VISIBLE_DEVICES= $PY tools/vla_teacher_v3/merge_v3.py --adapter "$SFT/best" --out "$MERGED" --dtype bf16 \
        2>&1 | tee "$SFT/logs/merge.log"
    [ ${PIPESTATUS[0]} -eq 0 ] || die "병합 실패"
fi
if has gen; then
    for spec in "main real" "far real" "far lowres" "far shuffle"; do
        set -- $spec; q=$1; v=$2
        stop_check "gen $q $v"; wait_free
        log "③ 관문 생성 $q/$v (E 2,000, 문장만)"
        $PY tools/vla_teacher_v3/extract_teacher_cache_v3.py --teacher A --model "$MERGED" --qtype "$q" --far_variant "$v" \
            --text_only --tokens_file "$E_FILE" --out_root "$GATE_ROOT" --data_dir "$DATA" --batch 16 \
            2>&1 | tee -a "$RES/gate_gen_${q}_${v}.log"
        [ ${PIPESTATUS[0]} -eq 0 ] || die "관문 생성 실패 $q/$v"
    done
fi
if has judge; then
    log "④ 판정(CPU, 사전 등록 규칙)"
    CUDA_VISIBLE_DEVICES= $PY tools/vla_teacher_v3/judge_v3_gate.py --gate_root "$GATE_ROOT" --data_dir "$DATA" \
        --out "$RES/gate_v3.json" 2>&1 | tee "$RES/judge.log"
    $PY -c "import json,sys; g=json.load(open('$RES/gate_v3.json'))['gates']; sys.exit(0 if g['PASS'] else 3)" \
        && touch "$RES/GATE_PASS" && log "관문 PASS" || log "관문 불통과 — GPU 추가 작업 없음(문서 §5)"
fi
