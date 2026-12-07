#!/bin/bash
# 지하주차장 지도 전체 재생성 (sv 컨테이너, cwd 무관). 주차면 정렬 → 주차장 lanelet → 교내 합친 지도(psim·CARLA) → CARLA 주차장 월드
#   bash sonata/hdmap/s7_lanelet/rebuild_parking_maps.sh
set -e; cd /workspace/sv; H=sonata/hdmap; V=sonata/slam/.venv/bin/python; M=/root/autoware_data/maps
$V $H/s5_vector/regularize_stalls.py $H/s5_vector/kookmin_parking_ug_v1_parking.gpkg $H/s5_vector/kookmin_parking_ug_v1_parking_reg.gpkg --drivable $H/s5_vector/kookmin_parking_ug_v1.gpkg | tail -2
$V $H/s7_lanelet/make_parking_map.py $H/s5_vector/kookmin_parking_ug_v1.gpkg $H/s5_vector/kookmin_parking_ug_v1_parking_reg.gpkg $H/s4_label/underground/labeled_5186.las \
   $H/s4_label/underground/level_5186_floor.npz $H/s3_georef/full/traj_5186.tum $H/s3_georef/full/levels.json $H/s7_lanelet/Kookmin_parking 2>&1 | grep -E "^lanelet|parking_space"
mkdir -p $M/Kookmin_parking; cp $H/s7_lanelet/Kookmin_parking/{lanelet2_map.osm,build_info.json,pointcloud_map.pcd,map_projector_info.yaml} $M/Kookmin_parking/
source /opt/ros/humble/setup.bash >/dev/null 2>&1; source /opt/autoware/setup.bash >/dev/null 2>&1; source /opt/hipad-venv/bin/activate   # lanelet2 + shapely
python3 $H/s7_lanelet/merge_campus_parking.py $M/Kookmin $M/Kookmin_parking $M/Kookmin_campus_parking | tail -1
python3 $H/s7_lanelet/merge_campus_parking.py $M/Kookmin_carla $M/Kookmin_parking $M/Kookmin_carla_parking --flat --pcd campus | tail -1
cp $M/Kookmin_carla/carla_map.xodr $M/Kookmin_carla_parking/
python3 $H/s7_lanelet/make_carla_parking_props.py $M/Kookmin_carla_parking $M/Kookmin_carla/carla_props.json
$V $H/s7_lanelet/make_carla_garage.py $M/Kookmin_carla_parking $M/Kookmin_carla/carla_map.xodr $H/s5_vector/kookmin_parking_ug_v1_parking_reg.gpkg
chown -R 1000:1000 $H/s5_vector $H/s7_lanelet
