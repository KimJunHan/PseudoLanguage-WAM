#!/usr/bin/env bash
# 수정(2026-11-25): 사용자 지시 "언어 세계 모델 확장 — (3) 결합 관문" — 새 파일.
# 교사 미래 결합 rescore 관문(docs/teacher_world_model_ext_20261125.md §5.2).
#   1) (선택, GPU) 학생 체크포인트가 바뀐 경우에만: train 부분집합 rescore 입력 기록(시드당 ≈ 23 분, 0.19 s/표본 × 7,034).
#      현 보고 모델(이전 최종 MCMC SFT 시드 0/1/2)은 기록이 이미 있어 이 단계가 필요 없다.
#   2) (CPU) 관문: 기록 + 교사 칸 → gate.json. GPU 불필요.
# 사용:
#   bash scripts/teacher_world_model/gate_future_rescore.sh                       # 현 보고 모델 기록으로 CPU 관문만
#   GPU=1 CKPTS="a.pth b.pth c.pth" CFG=configs/... OUT=results/... bash ...      # 새 학생: 기록부터(사용자 승인 뒤)
set -euo pipefail
cd "$(dirname "$0")/../.."
source /home1/irteam/data-vol1/hipad_env.sh
OUT=${OUT:-results/teacher_world_model_20261125/gate}
CFG=${CFG:-configs/nuscenes/v2_teacher/stage2/test_e3_nuim.py}
DUMPS=()
if [[ -n "${CKPTS:-}" ]]; then
  : "${GPU:?새 기록에는 GPU 번호가 필요하다(사용자 승인 뒤)}"
  k=0
  for c in $CKPTS; do
    d="$OUT/dump_s$k"; mkdir -p "$d"
    if [[ ! -f "$d/dump.pt" ]]; then
      CUDA_VISIBLE_DEVICES=$GPU HIPAD_ALLOW_GPU0=$([[ $GPU == 0 ]] && echo 1 || echo 0) HIPAD_DAF_DETERMINISTIC=1 PYTHONPATH=. \
        python tools/select_splat_rescore.py dump "$CFG" "$c" --out "$d" --scene_stride 4
    fi
    CUDA_VISIBLE_DEVICES="" PYTHONPATH=. SELECT_THREADS=8 python tools/select_splat_rescore.py select "$CFG" --out "$d" --checkpoint "$c"
    DUMPS+=("$d"); k=$((k+1))
  done
else
  DUMPS=(results/eval_prevfinal_m0_ema_det_sel/splat_rescore_trainsel results/eval_prevfinal_m1_ema_det_sel/splat_rescore_trainsel
         results/eval_prevfinal_m2_ema_det_sel/splat_rescore_trainsel)
fi
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 SELECT_THREADS=8 PYTHONPATH=. nice -n 10 \
  python tools/teacher_world_model/gate_future_rescore.py --out "$OUT" --config "$CFG" --dumps "${DUMPS[@]}"
