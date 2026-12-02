#!/bin/bash
# 수정(2026-12-02): 교사 재생성 v3 — 시작점 (나) 관문 경로. 사용자 결정 12-02 00:0x "누씬 질문-답변을 다시 받아 원래 체인을 재현
#   — 성능을 엄밀하게 확인하려면". v2 체인(원본 Qwen2-VL-2B → 공개 QA 전체 미세조정 → LoRA SFT → 병합)을 그대로 재현하고
#   SFT 자료만 v3(Q1 16 칸 + Q2 Far, 2 조각 띠)로 바꾼다. 따뜻한 시작판 run_v3_nusc_gate.sh 는 그대로 둔다(쓰지 않음).
#   ⓪ QA fold A(run_v3r_qa_fold.sh 와 같은 폴더·잠금 — 다른 프로세스가 돌리는 중이면 끝날 때까지 기다림)
#   → ① SFT v3 fold A(base = qa_full_v3r_foldA/best, v2 SFT 레시피: 2 에폭·배치 8×2·lr 2e-4·LoRA r16/α32 attn+mlp·hold-out 400·저장 200)
#   → ② 병합(CPU, fp32 = v2 merged_fold*_qa 와 같은 dtype) → ③ E 2,000 관문 생성(Q1 real, Q2 real/lowres/shuffle — 문장만)
#   → ④ 판정(CPU, docs/teacher_regen_v3_20261201.md §5 사전 등록 규칙 그대로; v2 비교 대상 = 기존 v2 교사 A 캐시 색인 답).
#   GRPO 는 넣지 않는다: v2 nuScenes GRPO best = step 0 = SFT 가중치(TODO 10-29) → 'QA → SFT → 병합' 이 v2 교사와 같은 사슬.
#   사용(사용자 승인 뒤, 사본으로):
#     source /home1/irteam/data-vol1/hipad_env.sh
#     cp scripts/vla_teacher_v3/run_v3r_nusc_gate.sh /tmp/run_v3r_gate_$(date +%m%d%H%M).sh
#     setsid nohup bash /tmp/run_v3r_gate_*.sh <GPU> > results/teacher_regen_v3_20261201/run_v3r_gate.log 2>&1 &
#   GPU 배정: nuScenes = GPU1(기본) 또는 공용 GPU0(HIPAD_ALLOW_GPU0=1). 다른 데이터셋 GPU 는 사용자 확인 없이 쓰지 않는다.
#   멈추기: touch results/teacher_regen_v3_20261201/STOP_v3r (단계 경계에서 멈춤). 재실행 = 끝난 단계 건너뜀, QA·SFT 는 latest 에서 재개.
#   환경: NEED_GB(60) MAX_WAIT_H(72) STAGES(qa,sft,merge,gen,judge) EPOCHS(2 = v2 SFT 레시피; 1 이면 step 수만 v2 와 같음)
set -u
GPU=${1:?GPU 번호}
export CUDA_VISIBLE_DEVICES=$GPU
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common.sh"
[ -n "${LD_LIBRARY_PATH:-}" ] || source /home1/irteam/data-vol1/hipad_env.sh
check_gpu 0
NEED_GB=${NEED_GB:-60}; MAX_WAIT_H=${MAX_WAIT_H:-72}; STAGES=${STAGES:-qa,sft,merge,gen,judge}; EPOCHS=${EPOCHS:-2}
DATA=data/vla_teacher/v3
RES=results/teacher_regen_v3_20261201
QA=results/vla_teacher/qa_full_v3r_foldA
SFT=results/vla_teacher/v3r_sft_foldA            # 새 폴더(기존 sft_fold*·v3_sft_fold* 와 겹치지 않음)
MERGED=results/vla_teacher/v3r_merged_foldA
GATE_ROOT=/home1/irteam/data-vol1/src/HiP-AD/data/nuscenes/laq_cache_v3r_gate
E_FILE=results/teacher_geom_accuracy_20261201/sets.json
export TOKENIZERS_PARALLELISM=false
mkdir -p "$RES" "$SFT/logs"
has() { case ",$STAGES," in *,"$1",*) return 0;; esac; return 1; }
stop_check() { [ -f "$RES/STOP_v3r" ] && die "STOP_v3r 파일 — $1 앞에서 멈춤"; }
wait_free() {   # 여유 메모리 대기(같은 GPU 의 다른 작업을 빼앗지 않음)
    local t0=$(date +%s) free
    while : ; do
        stop_check "대기 중"
        free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$GPU" | head -1)
        [ "$free" -ge $((NEED_GB * 1024)) ] && return 0
        [ $(( $(date +%s) - t0 )) -gt $((MAX_WAIT_H * 3600)) ] && die "여유 메모리 ${NEED_GB}GB 대기 ${MAX_WAIT_H}h 초과"
        log "GPU$GPU 여유 ${free}MiB < ${NEED_GB}GB — 10분 대기"; sleep 600
    done
}
[ -f "$DATA/stats_train.json" ] && [ -f "$DATA/teacher_far_train.jsonl" ] || die "$DATA 정답 없음 — 먼저 gen_teacher_gt_v3.py(CPU)"
exec 9>"$RES/.gate_v3r.lock"; flock -n 9 || die "v3r 관문 경로가 이미 실행 중"

if has qa && [ ! -f "$QA/.done" ]; then
    stop_check "QA A"
    mkdir -p "$QA"
    if ! ( exec 8>"$QA/.run.lock"; flock -n 8 ); then    # 다른 프로세스(run_v3r_qa_fold.sh <GPU> A)가 학습 중 → 끝날 때까지 기다림
        log "⓪ QA fold A 가 다른 프로세스에서 실행 중 — $QA/.done 대기"
        while [ ! -f "$QA/.done" ]; do
            stop_check "QA A 대기"
            ( exec 8>"$QA/.run.lock"; flock -n 8 ) && [ ! -f "$QA/.done" ] && die "QA A 프로세스가 .done 없이 끝남 — $QA/train.out 확인"
            sleep 600
        done
    else
        log "⓪ QA fold A (이 GPU)"
        NEED_GB=$NEED_GB MAX_WAIT_H=$MAX_WAIT_H bash "$HERE/run_v3r_qa_fold.sh" "$GPU" A || die "QA fold A 실패"
    fi
fi
[ -f "$QA/.done" ] && [ -f "$QA/best/qa_meta.json" ] || { has sft && die "QA fold A 미완료($QA/.done·best 없음)"; }

if has sft && [ ! -f "$SFT/.done" ]; then
    stop_check SFT; wait_free
    R=(); [ -f "$SFT/latest/trainer_state.pt" ] && R=(--resume)
    log "① SFT v3 fold A (base $QA/best, ${EPOCHS} 에폭) ${R[*]:-}"
    $PY tools/vla_teacher_v3/sft_v3.py --fold A --data_dir "$DATA" --base "$QA/best" --out "$SFT" --dtype fp32 \
        --epochs "$EPOCHS" --batch 8 --accum 2 --lr 2e-4 --lora_r 16 --lora_alpha 32 --lora_targets attn_mlp \
        --holdout_every 400 --save_every 200 --max_answer_tokens 1100 --max_vram_gb 110 \
        "${R[@]}" 2>&1 | tee -a "$SFT/logs/train.log"
    [ ${PIPESTATUS[0]} -eq 0 ] || die "SFT 실패(비유한 값이면 원인 진단 — 재시도·건너뛰기 금지). 로그 $SFT/logs/train.log"
    touch "$SFT/.done"
fi
if has merge && [ ! -f "$MERGED/teacher_meta.json" ]; then
    stop_check merge
    log "② 병합 $SFT/best → $MERGED (CPU, fp32)"
    CUDA_VISIBLE_DEVICES= $PY tools/vla_teacher_v3/merge_v3.py --adapter "$SFT/best" --out "$MERGED" --dtype fp32 \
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
            2>&1 | tee -a "$RES/gate_v3r_gen_${q}_${v}.log"
        [ ${PIPESTATUS[0]} -eq 0 ] || die "관문 생성 실패 $q/$v"
    done
fi
if has judge; then
    log "④ 판정(CPU, 사전 등록 규칙 §5 그대로)"
    CUDA_VISIBLE_DEVICES= $PY tools/vla_teacher_v3/judge_v3_gate.py --gate_root "$GATE_ROOT" --data_dir "$DATA" \
        --out "$RES/gate_v3r.json" 2>&1 | tee "$RES/judge_v3r.log"
    [ ${PIPESTATUS[0]} -eq 0 ] || die "판정 실패"
    $PY -c "import json,sys; g=json.load(open('$RES/gate_v3r.json'))['gates']; sys.exit(0 if g['PASS'] else 3)" \
        && touch "$RES/GATE_PASS_v3r" && log "관문 PASS" || log "관문 불통과 — GPU 추가 작업 없음(문서 §5)"
fi
