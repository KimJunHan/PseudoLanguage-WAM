#!/bin/bash
# 설정별 시나리오 벤치마크 (sv 컨테이너 안, bash -ic): 설정마다 drive 모드를 새로 띄우고 시나리오 종류마다 REPS 번 → logs/scenario_results.csv
#   CONFIGS="A:SAFETY=false B:SAFETY=true" REPS=3 bash scripts/bench_scenarios.sh ; 요약: python3 scripts/scenario_summary.py
cd /workspace/sv
CONFIGS=${CONFIGS:-"A_pid:SAFETY=false B_safety:SAFETY=true"}
REPS=${REPS:-3}
TYPES=${TYPES:-ped_occluded,bike_occluded,scooter_cutin,ped_dart,moto_cross,construction,construction_closure}
for c in $CONFIGS; do
    tag=${c%%:*}; envs=${c#*:}
    echo "=== $tag ($envs) $(date +%T)"
    bash scripts/stop_autoware.sh >/dev/null 2>&1; pkill -f "carla_freeca[m]"; pkill -f "gt_localize[r]"; pkill -f "spawn_walker[s]"; pkill -f "scripts/scenario[s].py"; sleep 5
    : > logs/hipad_node.log
    env ${envs//,/ } CARLA_HOST=localhost CARLA_PORT=2100 DRIVE=true LOC_GT=true LAYERS=false WALKERS=20 SCENARIOS=false SENSOR_KIT=sonata FREECAM=false \
        bash scripts/run_autoware.sh Kookmin_carla_3d tf > logs/bench_launch_$tag.log 2>&1
    for i in $(seq 120); do grep -q "drive    v=" logs/hipad_node.log 2>/dev/null && break; sleep 5; done
    grep -q "drive    v=" logs/hipad_node.log || { echo "$tag: 주행 시작 안 됨"; continue; }
    SCEN_MAP=Kookmin_carla_3d SCEN_TAG=$tag timeout 5400 python3 -u scripts/scenarios.py --host localhost --port 2100 --gap 8 --reps $REPS --types $TYPES > logs/bench_$tag.log 2>&1
    tail -1 logs/bench_$tag.log
done
bash scripts/stop_autoware.sh >/dev/null 2>&1
python3 scripts/scenario_summary.py
