#!/bin/bash
# 수정(2026-12-02): 교사 v3 시작점 (나) — 사용자 결정 12-02 00:0x "누씬 질문-답변을 다시 받아 원래 체인을 재현".
#   nuScenes 공개 QA(NuScenes-QA + DriveLM-nuScenes v1.1) 전체 미세조정 1 fold. 원 실행(results/vla_teacher/run_qa_full_2fold.sh)과
#   같은 인자(--train_vision --max_vram_gb 80 --drop_trainer_state_on_finish; 시각 인코더는 실제 동결)와 같은 기본 하이퍼파라미터
#   (lr 1e-6/1e-5, 배치 2×8, 1 에폭, fp32·math SDPA). 출력만 새 폴더 results/vla_teacher/qa_full_v3r_fold<F>(기존 산출물 무접촉).
#   사용(사용자 승인 뒤, 사본으로 — 실행 중 스크립트 편집 금지):
#     source /home1/irteam/data-vol1/hipad_env.sh
#     cp scripts/vla_teacher_v3/run_v3r_qa_fold.sh /tmp/run_v3r_qa_B_$(date +%m%d%H%M).sh
#     setsid nohup bash /tmp/run_v3r_qa_B_*.sh <GPU> B > results/teacher_regen_v3_20261201/run_v3r_qa_B.log 2>&1 &
#   fold A 는 run_v3r_nusc_gate.sh 가 같은 규칙으로 부른다(같은 폴더 잠금 — 동시에 두 번 돌지 않음).
#   멈추기: touch results/teacher_regen_v3_20261201/STOP_v3r (시작 전·대기 중에만 확인). 재실행 = latest 에서 --resume.
#   환경: NEED_GB(50; NAVSIM QA 실측 최대 43 GB) MAX_WAIT_H(72)
set -u
GPU=${1:?GPU 번호}; F=${2:?fold A|B}
case "$F" in A|B) ;; *) echo "fold 는 A 또는 B"; exit 2;; esac
export CUDA_VISIBLE_DEVICES=$GPU
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
[ -n "${LD_LIBRARY_PATH:-}" ] || source /home1/irteam/data-vol1/hipad_env.sh   # libGL 등 sysdeps(프로젝트 CLAUDE.md)
check_gpu 0
NEED_GB=${NEED_GB:-50}; MAX_WAIT_H=${MAX_WAIT_H:-72}
RES=results/teacher_regen_v3_20261201
OUT=results/vla_teacher/qa_full_v3r_fold$F
QA_DIR=data/vla_teacher/qa
export TOKENIZERS_PARALLELISM=false
mkdir -p "$RES" "$OUT"
[ -f "$OUT/.done" ] && { log "QA fold $F 이미 완료($OUT/.done)"; exit 0; }
[ -f "$QA_DIR/qa_manifest.json" ] || die "$QA_DIR/qa_manifest.json 없음 — 먼저 make_qa_data.py(CPU)"
exec 8>"$OUT/.run.lock"; flock -n 8 || die "QA fold $F 가 이미 다른 프로세스에서 실행 중"
t0=$(date +%s)
while : ; do
    [ -f "$RES/STOP_v3r" ] && die "STOP_v3r — QA fold $F 시작 전 멈춤"
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$GPU" | head -1)
    [ "$free" -ge $((NEED_GB * 1024)) ] && break
    [ $(( $(date +%s) - t0 )) -gt $((MAX_WAIT_H * 3600)) ] && die "여유 메모리 ${NEED_GB}GB 대기 ${MAX_WAIT_H}h 초과"
    log "GPU$GPU 여유 ${free}MiB < ${NEED_GB}GB — 10분 대기"; sleep 600
done
R=()
if [ -f "$OUT/latest/trainer_state.pt" ]; then R=(--resume)
elif [ -d "$OUT/final" ]; then touch "$OUT/.done"; log "final 있음 — 완료로 표시"; exit 0
fi
log "QA fold $F 시작 → $OUT ${R[*]:-}"
$PY tools/vla_teacher/train_qa_full.py --fold "$F" --qa_dir "$QA_DIR" --out "$OUT" --train_vision --max_vram_gb 80 \
    --drop_trainer_state_on_finish "${R[@]}" >> "$OUT/train.out" 2>&1
rc=$?
[ $rc -eq 0 ] || die "QA fold $F 실패 rc=$rc(비유한 값이면 원인 진단 — 재시도·건너뛰기 금지). 로그 $OUT/train.out"
[ -f "$OUT/best/qa_meta.json" ] && [ -d "$OUT/final" ] || die "QA fold $F: best/final 없음"
touch "$OUT/.done"; log "QA fold $F 완료"
