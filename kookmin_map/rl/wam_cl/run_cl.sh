#!/usr/bin/env bash
# WAM(LaQ-AD GRPO full_s0 EMA 학생 + v2 병합 교사 fold A) B2D 폐쇄루프 — 로컬 PC 판(소수 경로, 제어기 비교용).
#   구성: 호스트 CARLA(rl/pid_track/carla_watchdog.sh, GPU0) ← 평가기(sv 컨테이너, hipad venv) + 에이전트(학생, GPU1)
#         + 교사 고속 서버(rl/teacher_lite/laq_teacher_server_fast.py, teacher venv, GPU1, 소켓 공유).
#   서버판 실행기(run_eval_b2d_laq_teacher_server_20261126.sh)와 같은 환경변수·평가기 인자. 다른 점: 교사 = 고속 서버(배치 1),
#   CARLA = 호스트(172.18.0.1), 경로 = 작은 xml, 집계는 평가기 checkpoint json 을 그대로 본다.
#   (sv 컨테이너) bash rl/wam_cl/run_cl.sh <이름> [routes.xml] [에이전트 py]
#     환경변수: PORT(2500) TM_PORT(8500) GPU(1) COMPILE(0) CTRL(b2d, 에이전트가 읽음)
set -u
NAME=${1:?이름}
ROUTES=${2:-/workspace/sv/rl/wam_cl/routes_ctrl6.xml}
R=/workspace/sv/third_party/PseudoLanguage-WAM
AGENT=${3:-/workspace/sv/rl/wam_cl/wam_b2d_agent.py}
PORT=${PORT:-2500}; TM_PORT=${TM_PORT:-8500}; GPU=${GPU:-1}; HOST=${CARLA_HOST_IP:-172.18.0.1}
OUT=/workspace/sv/rl/wam_cl/runs/$NAME
mkdir -p "$OUT"
CFG=$R/configs/b2d/v2_teacher/stage2/test_e3_nuim.py
CKPT=/workspace/sv/laq_ckpts/local_pc/b2d/student_grpo_full_s0/final_ema.pth
TPY=/workspace/sv/.venvs/teacher/bin/python
PY=/opt/hipad-venv/bin/python

# 서버판 실행기와 같은 교사·평가 환경변수
export LAQ_TEACHER_FOLD=A
export LAQ_TEACHER_MODEL=/workspace/sv/laq_ckpts/results/vla_teacher/b2d/b2d_merged_foldA_qa
export LAQ_TEACHER_LAYER=18 LAQ_TEACHER_DTYPE=bf16 LAQ_TEACHER_ATTN=sdpa
export LAQ_TEACHER_CACHE_ROOT=$R/data/bench2drive/laq_cache
export LAQ_TEACHER_BUILDER=laq_teacher_client_b2d_20261118:build
export LAQ_TEACHER_TIMEOUT_S=540 LAQ_TEACHER_CONNECT_TIMEOUT_S=900 LAQ_TEACHER_FATAL_EXIT=1
export LAQ_TEACHER_LOG=$OUT/teacher_client.jsonl
export HIPAD_DAF_DETERMINISTIC=1
export LAQ_TEACHER_SERVER_AUTHKEY=$(head -c 16 /dev/urandom | od -An -tx1 | tr -d ' \n')
export LAQ_TEACHER_SERVER_SOCKET=/tmp/laq_teacher_${NAME}.sock
export PYTHONPATH=/workspace/sv/third_party/carla_pyapi:$R/bench2drive/leaderboard:$R/bench2drive/leaderboard/team_code:$R/bench2drive/scenario_runner:$R:/workspace/sv/rl/pid_track${PYTHONPATH:+:$PYTHONPATH}
export SCENARIO_RUNNER_ROOT=$R/bench2drive/scenario_runner LEADERBOARD_ROOT=$R/bench2drive/leaderboard CHALLENGE_TRACK_CODENAME=SENSORS
export IS_BENCH2DRIVE=True PLANNER_TYPE=traj TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU
export SAVE_PATH=$OUT/save ROUTES=$ROUTES
export CARLA_ROOT=/workspace/sv/third_party/carla_pyapi   # 평가기가 읽기만 함(서버 기동 코드는 주석 처리됨)
mkdir -p "$SAVE_PATH"

rm -f "$LAQ_TEACHER_SERVER_SOCKET"
EXTRA=""; [ "${COMPILE:-0}" = 1 ] && EXTRA="--compile"
setsid "$TPY" /workspace/sv/rl/teacher_lite/laq_teacher_server_fast.py --fold A --model "$LAQ_TEACHER_MODEL" \
    --socket "$LAQ_TEACHER_SERVER_SOCKET" --cache_root "$LAQ_TEACHER_CACHE_ROOT" --log "$OUT/teacher_server.jsonl" $EXTRA \
    > "$OUT/teacher_server.log" 2>&1 &
TS=$!
cleanup() { kill -TERM -- -$TS 2>/dev/null; sleep 3; kill -KILL -- -$TS 2>/dev/null; rm -f "$LAQ_TEACHER_SERVER_SOCKET"; }
trap cleanup EXIT
for i in $(seq 1 1200); do
    [ -S "$LAQ_TEACHER_SERVER_SOCKET" ] && break
    kill -0 $TS 2>/dev/null || { echo "[중단] 교사 서버 종료"; tail -20 "$OUT/teacher_server.log"; exit 2; }
    sleep 1
done
echo "[$(date '+%F %T')] 교사 서버 준비 ($i s)"
cd $R
"$PY" $R/bench2drive/leaderboard/leaderboard/leaderboard_evaluator.py --routes="$ROUTES" --repetitions=1 --track=SENSORS \
    --checkpoint="$OUT/ckpt.json" --debug-checkpoint="$OUT/live.txt" --agent="$AGENT" --agent-config="$CFG+$CKPT+$NAME" \
    --debug=0 --record= --resume=True --host=$HOST --port=$PORT --traffic-manager-port=$TM_PORT --gpu-rank=$GPU \
    > "$OUT/eval.log" 2>&1
RC=$?
echo "[$(date '+%F %T')] 평가기 종료 rc=$RC"
