#!/bin/bash
# 수정(2026-11-19): 새 파일 — equiv_agent_vs_runner_b2d.py 실행(공용 GPU0, 폐쇄루프 에이전트와 같은 환경변수). 인자: [ticks] [clip]
R=/home1/irteam/data-vol1/src/HiP-AD_refactor; O=$R/results/ros2_verify_20261119; N=${1:-30}; CLIP=${2:-AccidentTwoWays_Town12_Route1102_Weather10}
source /home1/irteam/data-vol1/hipad_env.sh; cd $R
export CARLA_ROOT=/home1/irteam/data-vol1/carla/CARLA_0.9.15
export PYTHONPATH=/home1/irteam/data-vol1/carla/pylib_cp310:$CARLA_ROOT/PythonAPI/carla:$R/bench2drive/leaderboard:$R/bench2drive/leaderboard/team_code:$R/bench2drive/scenario_runner:$R${PYTHONPATH:+:$PYTHONPATH}
export SCENARIO_RUNNER_ROOT=$R/bench2drive/scenario_runner LEADERBOARD_ROOT=$R/bench2drive/leaderboard CHALLENGE_TRACK_CODENAME=SENSORS
export IS_BENCH2DRIVE=True PLANNER_TYPE=traj OPENBLAS_CORETYPE=SkylakeX TOKENIZERS_PARALLELISM=false CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0 HIPAD_ALLOW_GPU0=1 HIPAD_DAF_DETERMINISTIC=1
S=$O/equiv_save_$(date +%H%M%S); mkdir -p $S   # 에이전트 setup 이 save_path 를 exist_ok=False 로 만들어 실행마다 새 폴더
export ROUTES=$O/equiv_route.xml SAVE_PATH=$S ROUTES_SUBSET=equiv
python tools/verify_ros2/equiv_agent_vs_runner_b2d.py --clip "$CLIP" --ticks "$N" --out $O/equiv_${CLIP}_${N}ticks.json
