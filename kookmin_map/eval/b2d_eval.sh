#!/bin/bash
# Bench2Drive 공식 프로토콜(220 routes)로 HiP-AD 폐루프 평가 — sv 컨테이너 안에서 실행.
#   bash eval/b2d_eval.sh                         # 220 routes 전체, GPU 0·1 에 worker 1개씩
#   ROUTES_XML=.../routes_debug.xml WORKERS=1 GPUS="1" bash eval/b2d_eval.sh   # 동작 확인용
#   ONLY_WORKER=0 GPUS="0 1" bash eval/b2d_eval.sh                           # 중단된 worker 0 만 같은 split/checkpoint 로 재개
#   집계: bash eval/b2d_summary.sh [eval_out/<NAME>]
#
# - HiP-AD 저장소의 B2D leaderboard·scenario_runner·hipad_b2d_agent.py 를 그대로 쓴다 (모델 단독, SafetyLayer·Autoware 없음).
#   evaluator 가 CARLA 서버를 직접 띄우고(크래시 시 kill·재시작) 하므로 CARLA 바이너리를 /opt/carla 에 마운트해 둔다
#   (~/carla_0915 = carla 이미지의 /home/carla + AdditionalMaps_0.9.15: Town06/07/11/12/13/15).
# - compose 의 carla 서비스(GPU0 점유)는 평가 중 멈춰 두는 것을 권장: docker compose stop carla
# - RESUME=True: 중단 후 다시 실행하면 checkpoint json 에서 이어서 한다.
set -e
WORK_DIR=${HIPAD_ROOT:-/opt/HiP-AD}
export CARLA_ROOT=${CARLA_ROOT:-/workspace/sv/eval/carla_shim}   # root 실행 거부 회피 shim → /opt/carla
NAME=${NAME:-hipad_b2d_stage2}
ROUTES_XML=${ROUTES_XML:-$WORK_DIR/bench2drive/leaderboard/data/bench2drive220.xml}
GPUS=(${GPUS:-0 1})
WORKERS=${WORKERS:-${#GPUS[@]}}
OUT=${OUT:-/workspace/sv/eval_out/$NAME}
CFG=$WORK_DIR/projects/configs/hipad_b2d_stage2.py
CKPT=$WORK_DIR/ckpts/hipad_stage2.pth
[ -x /opt/carla/CarlaUE4.sh ] || { echo "CARLA 없음: /opt/carla (docker-compose 의 ~/carla_0915 마운트 확인)"; exit 1; }
mkdir -p "$OUT/splits" "$OUT/logs"

# routes 를 WORKERS 개로 분할 (route 순서 유지, 연속 블록).  ONLY_WORKER=i 면 기존 split 을 유지하고 worker i 만 (재개용)
[ -n "$ONLY_WORKER" ] || python - "$ROUTES_XML" "$WORKERS" "$OUT/splits" <<'EOF'
import sys, xml.etree.ElementTree as ET
src, n, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
routes = ET.parse(src).getroot().findall("route")
k, m = divmod(len(routes), n)
for i in range(n):
    part = routes[i * k + min(i, m):(i + 1) * k + min(i + 1, m)]
    root = ET.Element("routes"); root.extend(part)
    ET.ElementTree(root).write(f"{out}/split_{i}.xml", encoding="utf-8", xml_declaration=True)
    print(f"split_{i}: {len(part)} routes")
EOF

# bench2drive 사본(py3.10 패치) — 원본은 이미지 안 /opt/HiP-AD/bench2drive
B2D=$(bash /workspace/sv/eval/prepare_b2d.sh /tmp/b2d_$NAME)
export PYTHONPATH=$WORK_DIR:/opt/carla/PythonAPI/carla:$B2D:$B2D/leaderboard:$B2D/scenario_runner:$PYTHONPATH
export SCENARIO_RUNNER_ROOT=$B2D/scenario_runner
export LEADERBOARD_ROOT=$B2D/leaderboard
export CHALLENGE_TRACK_CODENAME=SENSORS IS_BENCH2DRIVE=True PLANNER_TYPE=traj
cd $WORK_DIR                                   # agent·config 의 상대 경로(plugin_dir 등) 기준 (projects.* import 는 PYTHONPATH 의 $WORK_DIR)
for ((i = 0; i < WORKERS; i++)); do
    [ -z "$ONLY_WORKER" ] || [ "$i" = "$ONLY_WORKER" ] || continue
    GPU=${GPUS[$((i % ${#GPUS[@]}))]}
    PORT=$((30000 + i * 200)); TM_PORT=$((50000 + i * 200))
    (
        export ROUTES=$OUT/splits/split_$i.xml SAVE_PATH=$OUT/vis GPU_RANK=$GPU
        mkdir -p "$SAVE_PATH"
        CUDA_VISIBLE_DEVICES=$GPU exec python -u $LEADERBOARD_ROOT/leaderboard/leaderboard_evaluator.py \
            --routes=$ROUTES --repetitions=1 --track=SENSORS \
            --checkpoint=$OUT/result_$i.json \
            --agent=$B2D/leaderboard/team_code/hipad_b2d_agent.py \
            --agent-config="$CFG+$CKPT+$NAME" \
            --debug=0 --resume=True --port=$PORT --traffic-manager-port=$TM_PORT --gpu-rank=$GPU
    ) > "$OUT/logs/worker_$i.log" 2>&1 &
    echo "worker $i: GPU $GPU port $PORT → $OUT/logs/worker_$i.log"
    sleep 10
done
wait
echo "done. 집계: bash eval/b2d_summary.sh $OUT"
