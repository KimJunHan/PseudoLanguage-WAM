#!/bin/bash
# 수정(2026-12-02): 새 파일 — 단계 ② NAVSIM 계획 체인(설계 docs/teacher_staged_rollout_20261202.md §4). **기동 금지 표시**:
#   단계 ① STAGE1_PASS=true 와 조정자 승인(GO 파일) 둘 다 있어야 첫 단계(②-0)만 실행한다. 긴 학습(②-2)은 별도 승인 파일이 있어야 한다.
#   ②-0·②-1 의 새 도구 3 개(NAVSIM mf_format 판·Objects 줄 재작성기·교사 강제 순전파 추출기)는 ②-0 통과 전에는 만들지 않는다 — 없으면 여기서 멈춘다.
set -euo pipefail
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
RD=results/teacher_staged_rollout_20261202; R2=$RD/stage2_navsim; mkdir -p $R2
log(){ echo "[$(date '+%F %T')] $*" | tee -a $R2/plan.log; }
python - <<PY || { log "단계 ① 미통과·미완료 → 멈춤"; exit 0; }
import json, sys
d = json.load(open("$RD/stage1_decision.json")); sys.exit(0 if d.get("STAGE1_PASS") is True else 1)
PY
[ -f $R2/GO_stage2_0 ] || { log "조정자 승인 파일 $R2/GO_stage2_0 없음 → 멈춤"; exit 0; }
ARM=$(python -c "import json;print(json.load(open('$RD/selection.json'))['selected'])")
for t in tools/teacher_staged_rollout/navsim_mf_format.py tools/teacher_staged_rollout/navsim_objects_rewrite.py tools/teacher_staged_rollout/navsim_forced_cache.py; do
  [ -f $t ] || { log "새 도구 없음: $t (②-0 승인 뒤 작성, ≈ 0.5–1 일) → 멈춤"; exit 0; }
done
# ②-0 전이 정확도(≈ 1.5 GPU-h): navtrain 교사 평가 1,000 표본 × 전방 3 캠, 선택 군 0 차 생성 → OpenScene GT 로 v2 NAVSIM 교사와 비교(사전 등록 부록 먼저)
log "②-0 시작 군=$ARM"
# ②-1 답 교체 캐시(detection·tracking 폴더만, 순전파 0.75 s/표본) — ②-0 PASS 뒤
# ②-2 MCMC SFT 이어 학습 3 군(v2 / 개선 / 개선 섞기), navtrain 장면 25 %, 시드 0 — $R2/GO_stage2_2 있을 때만
# ②-3 held 판정 → navtest 1 회
log "②-0 이후 단계는 판정 파일이 생긴 뒤 이 스크립트를 다시 작성·검토해 기동(현재는 계획 단계)"
