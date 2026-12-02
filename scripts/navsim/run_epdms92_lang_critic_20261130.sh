#!/bin/bash
# 신규(2026-11-30): NAVSIM EPDMS ≥ 92 언어 경로 (c) 교사 비평가 — 사용자 승인 뒤에만. 실행은 사본으로(실행 중 편집 금지).
#   GPU: 승인된 1 장(GPU0 은 HIPAD_ALLOW_GPU0=1 필요). 교사 A·B 를 같은 GPU 에서 순서대로(각 ≈ 4–5 GB bf16).
#   중단: $OUT/STOP 파일(각 교사 출력 폴더) — 저장 뒤 종료, 다시 실행하면 이어서.
#   예상: 사슬 창 45,210 ≈ 3–5 h + navtest 12,146 ≈ 1–1.5 h (H200, 스모크로 s/token 확인 뒤 갱신).
set -euo pipefail
[ "${EPDMS92_LANG_CRITIC_APPROVED:-0}" = "1" ] || { echo "[거부] EPDMS92_LANG_CRITIC_APPROVED=1 필요(사용자 승인)"; exit 1; }
[ -n "${CUDA_VISIBLE_DEVICES:-}" ] || { echo "[거부] CUDA_VISIBLE_DEVICES 지정 필요"; exit 1; }
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source /home1/irteam/data-vol1/hipad_env.sh
PY=/home1/irteam/data-vol1/anaconda3/envs/hipad_bw/bin/python
W=results/navsim_epdms92_lang_20261130/critic
export OPENBLAS_CORETYPE=SkylakeX OMP_NUM_THREADS=4
# 1) GPU 스모크: 교사 A 8 token, 전체 순전파 대조 8 회(허용 0.05) — 실패하면 중단
$PY tools/navsim/epdms92_lang/teacher_critic.py --teacher A --inputs $W/inputs_chain.npz --out $W/smoke_A --max_tokens 8 --check_full 8 > $W/smoke_A.log 2>&1
grep -q CRITIC_DONE $W/smoke_A.log || { echo SMOKE_FAIL; exit 1; }
# 2) 본 실행
for SPLIT in chain navtest; do
  for T in A B; do
    $PY tools/navsim/epdms92_lang/teacher_critic.py --teacher $T --inputs $W/inputs_$SPLIT.npz --out $W/${SPLIT}_$T --check_full 8 \
      > $W/${SPLIT}_$T.log 2>&1
    grep -q CRITIC_DONE $W/${SPLIT}_$T.log || { echo "FAIL $SPLIT $T"; exit 1; }
    [ -e $W/${SPLIT}_$T/STOP ] && { echo "STOPPED $SPLIT $T"; exit 0; }
  done
done
echo CRITIC_ALL_DONE
