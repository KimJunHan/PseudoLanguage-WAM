#!/bin/bash
# 수정(2026-11-05): navhard_two_stage 학생 추론 + EPDMS(평가 전용 — navhard 로 학습·모델 선택 금지). 새 파일, 미기동(GPU3, 사용자 승인 후).
#   선행: (1) data/infos/navsim_navhard_20261105/navsim_navhard_two_stage.pkl (build_navhard_infos.py)
#         (2) data/infos/navsim_navhard_20261105/teacher_map_navhard.pkl (build_navhard_teacher_map.py, CPU)
#         (3) data/navsim/laq_cache_navhard 교사 캐시(extract_teacher_cache_navhard.py, GPU — 승인 필요) + --verify 통과
#   흐름: navtest test config → navhard config 생성(make_navhard_test_cfg.py) → tools/test.py(batch 1, 시간 뱅크 장면 경계 초기화)
#         → $OUT/navsim_pred.pkl(5,912 token) → scripts/navsim/run_navhard_eval_cpu8.sh(워커 8) → $OUT/epdms/navhard_epdms.txt
#   사용: bash scripts/navsim/run_navhard_infer.sh <test config(navtest)> <ckpt> <out_dir>
#   예:   bash scripts/navsim/run_navhard_infer.sh configs/navsim/v2_teacher/stage2/test.py \
#             results/hipad_navsim_laq_v2_teacher_stage2/iter_<M2>_ema.pth evaluation/hipad_navsim_laq_v2_teacher_stage2_ema_navhard
set -euo pipefail
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-3}
source /home1/irteam/data-vol1/hipad_env.sh
source scripts/common.sh
TCFG=${1:?test config}; CKPT=${2:?ckpt}; OUT=${3:?out_dir}
D=data/infos/navsim_navhard_20261105
INFOS=$D/navsim_navhard_two_stage.pkl
MAP=$D/teacher_map_navhard.pkl
EGO=$D/navsim_ego_input_navhard.pkl  # 수정(2026-11-06): navhard E2 ego_input — E2 config 에서만 쓰임(없으면 make_navhard_test_cfg.py 가 실패)
CACHE=${NAVHARD_CACHE:-data/navsim/laq_cache_navhard}
for f in "$INFOS" "$MAP" "$CKPT" "$TCFG"; do [ -f "$f" ] || die "없음: $f"; done
CUDA_VISIBLE_DEVICES="" $PY tools/navsim/extract_teacher_cache_navhard.py --verify --out_root "$(realpath "$CACHE")" \
    || die "navhard 교사 캐시 불완전: $CACHE"
check_gpu 0
mkdir -p "$OUT"
NCFG="$OUT/navhard_test_cfg.py"
CUDA_VISIBLE_DEVICES="" $PY tools/navsim/make_navhard_test_cfg.py --base "$TCFG" --out "$NCFG" \
    --infos "$INFOS" --map "$MAP" --cache_root "$CACHE" --jsonfile_prefix "$OUT" \
    --ego_input "$EGO"  # 수정(2026-11-06): navhard E2 ego_input
if [ ! -f "$OUT/.infer_done" ]; then
    run_eval "$NCFG" "$CKPT" "$OUT" || die "navhard 추론 실패"
    [ -f "$OUT/navsim_pred.pkl" ] || die "$OUT/navsim_pred.pkl 없음"
    touch "$OUT/.infer_done"
fi
bash scripts/navsim/run_navhard_eval_cpu8.sh "$OUT/navsim_pred.pkl" "$OUT/epdms" "$INFOS"
