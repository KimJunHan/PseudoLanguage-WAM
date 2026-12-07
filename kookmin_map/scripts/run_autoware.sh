#!/bin/bash
# sv 컨테이너 안에서: Autoware(e2e_simulator, CARLA 연동) + HiP-AD 노드를 백그라운드로 기동.
#   [LITE=S1|S2|S3|S4] bash scripts/run_autoware.sh [Town01] [tf|b2d_default]   (LITE: HiP-AD 경량화 프리셋)
#   로그: logs/autoware.log, logs/hipad_node.log   종료: bash scripts/stop_autoware.sh
# 맵은 /root/autoware_data/maps/<Town> (lanelet2_map.osm, pointcloud_map.pcd, map_projector_info.yaml)
# rviz 는 호스트 X 화면에 뜬다 (RVIZ=false 로 끌 수 있음).
# PERCEPTION=false(기본): Autoware perception 대신 HiP-AD 출력을 /perception/object_recognition/objects 로 낸다.
#   (Autoware 인식 모델 아티팩트(/root/autoware_data/lidar_centerpoint 등)가 이미지에 없음)
# PERCEPTION=true: Autoware perception 도 띄우고 HiP-AD 는 비교용 /hipad/* 로 낸다 (아티팩트 필요).
# DRIVE=true: HiP-AD planning 으로 ego 직접 운전 (Autoware planning/control off, CARLA Traffic Manager NPC 차량 30대
#   + 보행자 WALKERS(기본 60)명). 경량화 기본값 LITE=S1 (motion head 를 유지해 planning 입력을 원본과 동일하게).
set -e
TOWN=${1:-Town01}
CALIB=${2:-tf}
PERCEPTION=${PERCEPTION:-false}
# carla_sensor_kit 은 측면 카메라 TF 가 좌우 반전돼 있어 tf_mirror_y=true 로 보정 (ros/hipad_node.py 참고)
if [ "$PERCEPTION" = true ]; then OUT_PRED=/hipad/objects; else OUT_PRED=/perception/object_recognition/objects; fi
# Autoware planning 모드(DRIVE=false, PERCEPTION=false)에서는 ros/planning_inputs.py 가 HiP-AD 출력을 10 Hz 로 중계한다
if [ "$PERCEPTION" != true ] && [ "${DRIVE:-false}" != true ]; then OUT_PRED=/hipad/objects_raw; fi
MAP=/root/autoware_data/maps/$TOWN
DRIVE=${DRIVE:-false}
if [ "${SENSOR_KIT:-carla}" = sonata ]; then              # 실차 소나타 DN8: 차종·색·센서 매핑 (아래 KIT_PREFIX 참고)
    EGO_TYPE=${EGO_TYPE:-vehicle.lincoln.mkz_2020}
    export AW_EGO_COLOR=${AW_EGO_COLOR:-28,30,33}         # 소나타 DN8 실차 = 검정에 가까운 짙은 회색 (100,104,108 은 CARLA 에서 거의 흰색으로 보였음)
    SENSOR_MAPPING=/workspace/sv/config/sensor_mapping_sonata.yaml
    STEER_OVERLAY=1
fi
if [ "$DRIVE" = true ]; then
    # ego 는 NPC 모델 목록(dodge/audi/model3/mini/mustang/lincoln/prius/nissan/crown/impala)에 없는 차종으로 구분
    AW_EXTRA="planning:=false control:=false use_traffic_manager:=True vehicle_type:=${EGO_TYPE:-vehicle.mercedes.coupe_2020}"
    NODE_EXTRA="-p drive:=true -p safety:=${SAFETY:-true} -p cruise_kmh:=${CRUISE_KMH:-60.0} -p max_kmh:=${MAX_KMH:-120.0} -p route_seed:=${ROUTE_SEED:-0} -p weather:=${WEATHER:-ClearNoon} -p map_threshold:=${MAP_THR:-0.3}"
    LITE=${LITE:-S1}
    # HiP-AD(B2D agent)는 sim 0.05 s 마다 추론·제어하도록 학습·튜닝됐다. 실시간 sim 에서는 추론(~0.25 s+)이
    # 따라가지 못해 2 Hz 로 떨어지고 검출·회전·복귀가 늦어진다. sim tick(0.05 s)당 벽시계 최소 간격을 늘려
    # sim 을 느리게 돌린다 (0.2 → 실시간의 1/4: 카메라 10 Hz(sim) 세트를 HiP-AD 가 빠짐없이 처리). 실시간: SIM_WALL_DT=0.05
    SIM_WALL_DT=${SIM_WALL_DT:-0.2}
    # 조향: interface 의 1차 지연 필터(0.2 s)와 |vel.x| 기반 steering_curve 배율을 끈 사본 사용 (B2D 와 동일하게 즉시·그대로).
    # 끄려면 STEER_PATCH=false. 상세: scripts/patch_carla_interface.py
    if [ "${STEER_PATCH:-true}" = true ]; then STEER_OVERLAY=1; fi
fi
SIM_WALL_DT=${SIM_WALL_DT:-0.05}
# 사용자 지도(예: Kookmin): 맵 폴더에 carla_map.xodr 가 있으면 CARLA 를 OpenDRIVE standalone 으로 생성하고
# carla_props.json(정육면체 건물)을 배치한다. interface 사본(patch_carla_interface.py)이 처리.
if [ -f "$MAP/carla_map.xodr" ]; then
    STEER_OVERLAY=1
    export AW_CARLA_XODR=$MAP/carla_map.xodr
    [ -f "$MAP/carla_props.json" ] && export AW_CARLA_PROPS=$MAP/carla_props.json
    export AW_TM_VEHICLES=${AW_TM_VEHICLES:-8}
fi
cd /workspace/sv
mkdir -p logs
[ -f "$MAP/lanelet2_map.osm" ] || { echo "맵 없음: $MAP"; exit 1; }

source /opt/ros/humble/setup.bash
source /opt/autoware/setup.bash
case "$TOWN" in *parking*|*garage*) bash /workspace/sv/scripts/parking_tune.sh apply;; *) bash /workspace/sv/scripts/parking_tune.sh restore >/dev/null 2>&1 || true;; esac   # 주차장 지도만 주행가능영역 확장
source ${VENV:-/opt/hipad-venv}/bin/activate

# rviz: autoware.rviz + HiP-AD 표시(카메라 패널에 HiP-AD 투영 영상, 벡터맵·계획 마커). RVIZ_CONFIG 로 덮어쓸 수 있음.
# 화면 추종 뷰 플러그인(ros/sv_rviz_view, colcon → install/rviz_view): 있으면 rviz 현재 뷰로 쓰고 view_director 가 구역별로 움직인다
if [ -f /workspace/sv/install/rviz_view/setup.bash ]; then source /workspace/sv/install/rviz_view/setup.bash; export SV_RVIZ_VIEW=1; fi
RVIZ_CONFIG=${RVIZ_CONFIG:-$(python scripts/make_rviz.py /opt/autoware/share/autoware_launch/rviz/autoware.rviz /tmp/hipad_autoware.rviz)}

if [ -n "${STEER_OVERLAY:-}" ]; then
    export PYTHONPATH=$(python scripts/patch_carla_interface.py /tmp/aw_overlay):$PYTHONPATH
    # Autoware 제어 모드에서도 적용: interface 의 steering_curve(|vel.x|) 스케일(world-x 성분 버그)과 저역통과가
    # MPC 조향을 왜곡해 곡선에서 연석에 걸렸다 (Kookmin_carla, 2026-11-20).
    if [ "${STEER_PATCH:-true}" = true ]; then
        export AW_STEER_TAU=${AW_STEER_TAU:-0} AW_STEER_RAW=${AW_STEER_RAW:-1}
    fi
fi

# CARLA 서버는 compose 의 carla 컨테이너. host 는 include 된 autoware_carla_interface 의 arg 로 전달된다.
# LOC_GT=true: NDT 대신 CARLA 진짓값 위치추정 (ros/gt_localizer.py). 평지 OpenDRIVE 월드(Kookmin_carla)에서 NDT yaw 가 틀어져 사용.
if [ "${LOC_GT:-false}" = true ]; then
    # ekf pose_gate_dist 완화 + 센서 설정 사본(GNSS 50 Hz, 라이다 2M pts/s)
    AW_EXTRA="${AW_EXTRA:-} pose_source:=none loc_config_path:=/workspace/sv/config/localization sensor_mapping_file:=/workspace/sv/config/sensor_mapping_dense.yaml"
fi
# BOUNDARY_DEP=false(기본): motion_velocity_planner 의 boundary_departure_prevention 을 끈다.
# 3.5 m 차로의 곡선에서 "critical departure" 로 정지한 채 복귀하지 못했다 (Kookmin_carla, 2026-11-20).
# LATERAL=mpc(기본) | pure_pursuit. 처음엔 인터페이스의 steering_curve 스케일링 때문에 MPC 가 곡선 바깥으로 밀렸으나(drive1)
# STEER_PATCH(AW_STEER_RAW=1) 뒤에는 MPC 가 낫다: Kookmin_carla r5 곡선(R 12 m, 3 m/s) 안쪽 파고듦 MPC 0.7 m vs PP 1.1 m,
# 헤어핀(R 7 m)도 MPC 만 통과 (logs/drive8~10.csv). PP 는 config/control/lateral/pure_pursuit.param.yaml 로 짧은 전방주시.
AW_EXTRA="${AW_EXTRA:-} lateral_controller_mode:=${LATERAL:-mpc}"
# AW_WALL_H: OpenDRIVE 월드의 도로 가장자리 연석 높이. 기본 0: 예각 교차로의 연결 lanelet(베지어)이 netconvert 의 작은 교차로
# 포장면 밖으로 나가므로 연석이 있으면 걸린다 (도로 밖은 carla_props.json 의 "ground" 바닥판이 받친다). NDT 용 점군 스캔은 0.3.
export AW_WALL_H=${AW_WALL_H:-0}
# pure pursuit 파라미터: 런치가 autoware_launch 패키지 안의 고정 경로(value=)를 쓰므로 repo 의 파일을 그 자리에 복사 (원본은 .orig)
PP_SRC=/workspace/sv/config/control/lateral/pure_pursuit.param.yaml; PP_DST=/opt/autoware/share/autoware_launch/config/control/trajectory_follower/lateral/pure_pursuit.param.yaml
if [ "${PP_PARAM:-true}" = true ] && [ -f "$PP_SRC" ]; then [ -f "$PP_DST.orig" ] || cp "$PP_DST" "$PP_DST.orig"; cp "$PP_SRC" "$PP_DST"; else [ -f "$PP_DST.orig" ] && cp "$PP_DST.orig" "$PP_DST"; fi
# SENSOR_KIT=sonata: ego 를 실차 소나타 DN8 센서 구성으로 (scripts/make_sonata_sensor_kit.py, sonata/sonata_6cam_calib.yaml):
#   카메라 6대 1280x720(~85°)·VLP-32C·GNSS/IMU 위치, 차종 lincoln.mkz_2020(소나타와 치수 거의 같음, CARLA 에 현대차 없음) 회색(AW_EGO_COLOR)
if [ "${SENSOR_KIT:-carla}" = sonata ]; then              # (차종·색·매핑은 맨 위에서 정함)
    KIT_PREFIX=$(python3 /workspace/sv/scripts/make_sonata_sensor_kit.py /tmp/aw_kit_sonata | tail -1)
    export AMENT_PREFIX_PATH=$KIT_PREFIX:$AMENT_PREFIX_PATH
fi
if [ "${BOUNDARY_DEP:-false}" != true ]; then AW_EXTRA="${AW_EXTRA:-} launch_boundary_departure_prevention_module:=false"; fi
# 지도 레이어: 맵 폴더에 layers/layers.yaml 이 있으면(sonata/hdmap/s8_layers/make_layers.py) 교내 레이어로 시작하고
# ros/map_layer_manager.py 가 ego·목표 위치에 따라 주차장 층(B1..)을 싣고 내린다. 끄려면 LAYERS=false
LAYER_ARG=""
if [ "${LAYERS:-true}" = true ] && [ -f "$MAP/layers/layers.yaml" ]; then LAYER_ARG="lanelet2_map_file:=layers/campus.osm"; fi
nohup ros2 launch autoware_launch e2e_simulator.launch.xml \
    map_path:=$MAP vehicle_model:=sample_vehicle sensor_model:=carla_sensor_kit \
    simulator_type:=carla carla_map:=$TOWN host:=${CARLA_HOST:-localhost} port:=${CARLA_PORT:-2000} \
    perception:=$PERCEPTION rviz:=${RVIZ:-true} rviz_config:=$RVIZ_CONFIG \
    max_real_delta_seconds:=$SIM_WALL_DT ${AW_EXTRA:-} $LAYER_ARG ${SENSOR_MAPPING:+sensor_mapping_file:=$SENSOR_MAPPING} \
    $([ "$DRIVE" != true ] && [ -n "${EGO_TYPE:-}" ] && echo vehicle_type:=$EGO_TYPE) > logs/autoware.log 2>&1 &
echo $! > logs/autoware.pid

nohup python -u ros/hipad_node.py --ros-args -p use_sim_time:=true -p calib_source:=$CALIB -p sync_slop:=${SYNC_SLOP:-0.1} -p tf_mirror_y:=${TF_MIRROR_Y:-true} -p lite:=${LITE:-full} ${NODE_EXTRA:-} \
    -r '~/output/objects':=$OUT_PRED -r '~/output/detected_objects':=/hipad/detected_objects \
    > logs/hipad_node.log 2>&1 &
echo $! > logs/hipad_node.pid
if [ "${LOC_GT:-false}" = true ]; then
    nohup python -u ros/gt_localizer.py --ros-args -p use_sim_time:=true > logs/gt_localizer.log 2>&1 &
    echo $! > logs/gt_localizer.pid
fi
# VIEW_DIRECTOR=true(기본): 교내↔지하주차장 전환 때 rviz 뷰·CARLA spectator 를 바꿈 (ros/view_director.py). 끄려면 false
if [ "${VIEW_DIRECTOR:-true}" = true ] && [ "$DRIVE" != true ]; then
    nohup python -u ros/view_director.py --ros-args -p use_sim_time:=true -p map_path:=$MAP -p carla_host:=${CARLA_HOST:-localhost} -p carla_port:=${CARLA_PORT:-2000} > logs/view_director.log 2>&1 &
    echo $! > logs/view_director.pid
fi
if [ "$PERCEPTION" != true ] && [ "$DRIVE" != true ]; then
    # Autoware planning 이 기다리는 obstacle_segmentation 점군·traffic_signals 를 대신 발행 (ros/planning_inputs.py)
    # OBJECTS=none 이면 HiP-AD 물체를 중계하지 않고 빈 목록 발행 (지도 검증 주행; 큐브 월드에서 HiP-AD 가 도로를 차로 오검출해 정지함)
    # MAX_VEL=<m/s> 로 전체 속도 상한 (예: 3.0; CARLA Kookmin 검증에서 4.17 m/s 로는 반경 ~25 m 곡선에서 연석에 걸림)
    nohup python -u ros/planning_inputs.py --ros-args -p use_sim_time:=true -p max_vel:=${MAX_VEL:-0} -p relay_objects:=$([ "${OBJECTS:-hipad}" = none ] && echo false || echo true) > logs/planning_inputs.log 2>&1 &
    echo $! > logs/planning_inputs.pid
fi
if [ "$DRIVE" = true ]; then
    # interface 가 ego·센서를 만든 뒤(=카메라 토픽 등장) 보행자 생성
    ( for i in $(seq 120); do ros2 topic list 2>/dev/null | grep -q CAM_FRONT/image_raw && break; sleep 2; done
      exec python -u scripts/spawn_walkers.py --n ${WALKERS:-60} ) > logs/walkers.log 2>&1 &
    echo $! > logs/walkers.pid
    # 돌발 시나리오(주차 차량·공사 구간·뛰어드는 보행자·횡단 오토바이·저속 자전거). 끄려면 SCENARIOS=false
    if [ "${SCENARIOS:-true}" = true ]; then
        nohup python -u scripts/scenarios.py ${SCENARIO_TYPES:+--types $SCENARIO_TYPES} > logs/scenarios.log 2>&1 &
        echo $! > logs/scenarios.pid
    fi
fi
echo "started: autoware pid $(cat logs/autoware.pid), hipad pid $(cat logs/hipad_node.pid)"
if [ -n "$LAYER_ARG" ]; then
    nohup python -u ros/map_layer_manager.py --ros-args -p map_path:=$MAP -p use_sim_time:=true > logs/map_layer_manager.log 2>&1 &
    echo "map layers: campus 로 시작, ros/map_layer_manager.py (log logs/map_layer_manager.log)"
fi
# CARLA 자유 시점 조작 창 (WASD/화살표, F 로 ego 따라가기 전환). 끄려면 FREECAM=false
if [ "${FREECAM:-true}" = true ] && [ -n "$DISPLAY" ]; then
    nohup bash -c "sleep 60; exec python -u scripts/carla_freecam.py --host ${CARLA_HOST:-localhost} --port ${CARLA_PORT:-2000}" > logs/carla_freecam.log 2>&1 &
    echo "freecam: CARLA 시점 조작 창 (scripts/carla_freecam.py, 60 s 뒤 열림)"
fi

