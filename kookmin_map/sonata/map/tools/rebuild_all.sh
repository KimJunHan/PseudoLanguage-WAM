#!/bin/bash
# bag 보정 도로망 → Lanelet2(실측 고도) + CARLA 용(평지) 지도 일괄 생성·설치. 호스트에서 실행.
#   bash sonata/map/tools/rebuild_all.sh        (xodr 변환은 sv 컨테이너의 carla 모듈을 docker compose exec 로 호출)
set -e
SV=/home/user/sv; MAP=$SV/sonata/map; SLAM=$SV/sonata/slam; AW=$HOME/autoware_data/maps
cd $SLAM && python3 fix_roads.py data out/final $MAP/lanelet2/roads_v1_ortho.json $MAP/lanelet2/roads_bag.json | tail -n 20
cp $MAP/lanelet2/roads_bag.json $MAP/lanelet2/roads.json
cd $MAP
# xodr 를 먼저 만들고, 그 교차로 연결 차로(netconvert 형상)를 Lanelet2 연결 lanelet 로 그대로 쓴다 (CARLA 도로와 일치)
python3 tools/make_carla_xodr.py osm lanelet2/roads.json carla/kookmin_roads.osm | tail -1
(cd $SV && docker compose exec -T sv bash -ic 'cd /workspace/sv/sonata/map && python3 tools/make_carla_xodr.py xodr carla/kookmin_roads.osm carla/kookmin.xodr && python3 tools/xodr_junctions.py carla/kookmin.xodr lanelet2/junctions.json' 2>&1 | grep -v 'job control\|terminal process' | tail -5)
python3 tools/make_lanelet2.py lanelet2 --roads lanelet2/roads.json --junctions lanelet2/junctions.json --ground $SLAM/out/final --no-pcd --preview lanelet2/preview.png | tail -1
cp $SLAM/out/final/pointcloud_map.pcd lanelet2/pointcloud_map.pcd
QT_QPA_PLATFORM=offscreen python3 tools/make_carla_buildings.py carla/buildings.json | tail -1
python3 tools/add_ground.py lanelet2 carla/buildings.json | tail -1   # 도로 밖 허공을 메우는 바닥판
mkdir -p $AW/Kookmin $AW/Kookmin_carla
cp lanelet2/lanelet2_map.osm lanelet2/map_projector_info.yaml lanelet2/pointcloud_map.pcd $AW/Kookmin/
cp carla/kookmin.xodr $AW/Kookmin/carla_map.xodr; cp carla/buildings.json $AW/Kookmin/carla_props.json
cp carla/kookmin.xodr $AW/Kookmin_carla/carla_map.xodr; cp carla/buildings.json $AW/Kookmin_carla/carla_props.json
python3 tools/make_lanelet2.py $AW/Kookmin_carla --roads lanelet2/roads.json --junctions lanelet2/junctions.json --no-pcd | tail -1
# CARLA 용 점군: CARLA 월드를 라이다로 스캔 (scripts/carla_make_pcd.py, CARLA 서버만 켜둔 상태). 실측 평탄화 점군은 flatten_pcd.py
[ -f $AW/Kookmin_carla/pointcloud_map.pcd ] || (cd $SV && docker compose exec -T sv bash -ic 'cd /workspace/sv && python scripts/carla_make_pcd.py --xodr /root/autoware_data/maps/Kookmin_carla/carla_map.xodr --props /root/autoware_data/maps/Kookmin_carla/carla_props.json --out /root/autoware_data/maps/Kookmin_carla/pointcloud_map.pcd' 2>&1 | tail -1)
echo "installed: $AW/Kookmin (실측 고도·점군), $AW/Kookmin_carla (평지)"
