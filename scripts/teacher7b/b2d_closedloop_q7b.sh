#!/bin/bash
# 수정(2026-11-25): 교사 7B 전환 준비 — 새 파일. B2D 폐쇄루프(교사 서버 판)를 7B 교사로 돌리는 감싸개. 원본 실행 스크립트
#   bench2drive/leaderboard/scripts/run_eval_b2d_laq_teacher_server_20261118.sh 는 그대로 두고 환경 변수만 7B 값으로 정해 exec 한다.
#   서버·빌더는 hidden_dim 을 모델 config 에서 읽고(builder self.D) 캐시 _meta 와 대조하므로 1536 하드코딩 없음(2026-11-25 확인).
# 사용(사용자 승인 뒤에만 — CARLA·GPU2 점유):
#   LAQ_TEACHER_FOLD=A CKPT=<7B 학생 최종 ckpt> ROUTE_SET=dev10 PARALLEL=4 NUM_SPLITS=4 bash scripts/teacher7b/b2d_closedloop_q7b.sh
#   점검만: DRYRUN=1 LAQ_TEACHER_FOLD=A CKPT=... bash scripts/teacher7b/b2d_closedloop_q7b.sh
# 메모리(실측 2026-11-25, GPU1 단독, 16 행 생성+4 행 재순전파): 7B 최대 예약 48.5 GiB(2B 34.9) → TS_GB 50.
#   220 경로 PARALLEL 8 이면 장부 예약 50 + 8 × 12 = 146 GB > H200 → NEED_GB_PER_TASK 11(실사용 ≈ 8.9 GB/경로, 11-25 GPU2 관측) 또는 PARALLEL 7.
set -u
R=/home1/irteam/data-vol1/src/HiP-AD_refactor
: "${LAQ_TEACHER_FOLD:?A|B 필요}"
: "${CKPT:?7B 학생 체크포인트 필요}"
export LAQ_TEACHER_FOLD CKPT
export LAQ_TEACHER_MODEL=${LAQ_TEACHER_MODEL:-$R/results/vla_teacher/b2d_q7b/b2d_merged_fold${LAQ_TEACHER_FOLD}}   # 7B 병합 교사(아직 없음)
export LAQ_TEACHER_LAYER=${LAQ_TEACHER_LAYER:-18}
export LAQ_TEACHER_CACHE_ROOT=${LAQ_TEACHER_CACHE_ROOT:-$R/data/bench2drive/laq_cache_q7b}
export CFG=${CFG:-$R/configs/teacher7b/b2d/v2_teacher/stage2/test_e3_nuim.py}
export RUN_NAME=${RUN_NAME:-hipad_b2d_laq_q7b_server_fold${LAQ_TEACHER_FOLD}}
export TS_GB=${TS_GB:-50}
export NEED_GB_PER_TASK=${NEED_GB_PER_TASK:-12}
python3 - "$LAQ_TEACHER_MODEL" "$LAQ_TEACHER_CACHE_ROOT" "$CFG" <<'PY' || exit 2
import json, os, sys
m, c, cfg = sys.argv[1:]
errs = []
if not os.path.isfile(os.path.join(m, "config.json")):
    errs.append(f"교사 모델 없음: {m}")
else:
    h = json.load(open(os.path.join(m, "config.json"))).get("hidden_size")
    if h != 3584: errs.append(f"교사 hidden_size {h} != 3584 (2B 교사를 물림?)")
mp = os.path.join(c, "context", "_meta.json")
if not os.path.isfile(mp):
    errs.append(f"7B 캐시 _meta 없음: {mp}")
elif json.load(open(mp)).get("hidden_dim") != 3584:
    errs.append(f"캐시 hidden_dim != 3584: {mp}")
if "teacher7b" not in cfg: errs.append(f"CFG 가 7B config 가 아님: {cfg}")
if errs:
    print("[거부] " + " / ".join(errs)); sys.exit(1)
print("[q7b] 교사·캐시·config 7B 확인")
PY
exec bash $R/bench2drive/leaderboard/scripts/run_eval_b2d_laq_teacher_server_20261118.sh "$@"
