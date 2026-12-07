#!/bin/bash
# sv 컨테이너 안에서: Autoware planning_simulator(지도 검증용, CARLA 없음)를 백그라운드로 기동.
#   bash scripts/run_psim.sh [Kookmin]     로그: logs/psim_<map>.log   종료: bash scripts/stop_autoware.sh
#   경로 시험: python3 sonata/map/tools/psim_route.py --start r5_fwd --goal r7a_bwd [--engage]
set -e
TOWN=${1:-Kookmin}
MAP=/root/autoware_data/maps/$TOWN
cd /workspace/sv; mkdir -p logs
[ -f "$MAP/lanelet2_map.osm" ] || { echo "맵 없음: $MAP"; exit 1; }
source /opt/ros/humble/setup.bash; source /opt/autoware/setup.bash
case "$TOWN" in *parking*|*garage*) bash /workspace/sv/scripts/parking_tune.sh apply;; *) bash /workspace/sv/scripts/parking_tune.sh restore;; esac
# ego 추종 뷰 + 교내↔주차장 화면 전환 (run_autoware.sh 와 같음; CARLA 없음)
if [ -f /workspace/sv/install/rviz_view/setup.bash ]; then source /workspace/sv/install/rviz_view/setup.bash; export SV_RVIZ_VIEW=1; fi
RVIZ_CONFIG=${RVIZ_CONFIG:-$(python3 scripts/make_rviz.py /opt/autoware/share/autoware_launch/rviz/autoware.rviz /tmp/psim_autoware.rviz)}
# 지도 레이어: 맵 폴더에 layers/layers.yaml 이 있으면(sonata/hdmap/s8_layers/make_layers.py) 교내 레이어로 시작하고
# ros/map_layer_manager.py 가 ego·목표 위치에 따라 주차장 층(B1..)을 싣고 내린다. 끄려면 LAYERS=false
LAYER_ARG=""
if [ "${LAYERS:-true}" = true ] && [ -f "$MAP/layers/layers.yaml" ]; then LAYER_ARG="lanelet2_map_file:=layers/campus.osm"; fi
nohup ros2 launch autoware_launch planning_simulator.launch.xml map_path:=$MAP \
    vehicle_model:=sample_vehicle sensor_model:=sample_sensor_kit rviz:=${RVIZ:-true} rviz_config:=$RVIZ_CONFIG $LAYER_ARG > logs/psim_$TOWN.log 2>&1 &
if [ "${VIEW_DIRECTOR:-true}" = true ]; then
    nohup /opt/hipad-venv/bin/python -u ros/view_director.py --ros-args -p map_path:=$MAP ${CARLA_VIEW_PORT:+-p carla_port:=$CARLA_VIEW_PORT} > logs/view_director.log 2>&1 &
fi
echo $! > logs/autoware.pid
echo "psim started: pid $(cat logs/autoware.pid), log logs/psim_$TOWN.log"
# CARLA_VIEW_PORT=2100: 떠 있는 CARLA 에 psim ego·시나리오 물체를 비춤 (scripts/carla_psim_mirror.py, CARLA_VIEW_LOAD=맵폴더 면 월드도 생성)
if [ -n "$CARLA_VIEW_PORT" ]; then
    pkill -f "[c]arla_psim_mirror.py" || true
    nohup /opt/hipad-venv/bin/python -u scripts/carla_psim_mirror.py --port $CARLA_VIEW_PORT ${CARLA_VIEW_LOAD:+--load $CARLA_VIEW_LOAD} ${CARLA_VIEW_REALZ:+--real_z} > logs/carla_mirror.log 2>&1 &
fi
if [ -n "$LAYER_ARG" ]; then
    nohup /opt/hipad-venv/bin/python -u ros/map_layer_manager.py --ros-args -p map_path:=$MAP -p psim_fix_z:=true > logs/map_layer_manager.log 2>&1 &
    echo "map layers: campus 로 시작, ros/map_layer_manager.py (log logs/map_layer_manager.log)"
fi
