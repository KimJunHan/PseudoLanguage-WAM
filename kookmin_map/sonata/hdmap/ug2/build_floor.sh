#!/bin/bash
# 새 bag(20261126_222704) 한 층의 주차장 지도: 라벨 → 층 필터 → 통로 → 주차면 → 정렬 → lanelet (sv 컨테이너 안)
#   bash ug2/build_floor.sh B1 T0 T1      (T0,T1: bag 시작 기준 초, 층에 들어가고 나온 시각)
set -e; cd /workspace/sv/sonata/hdmap; F=$1; P=../slam/.venv/bin/python; O=ug2/$F; mkdir -p $O
TR=ug2/georef_z/traj_5186.tum; SC=../slam/data_ug2/scans
$P - <<PY
import numpy as np, json
T=np.loadtxt("$TR"); t0=T[0,0]
json.dump({"underground":[[t0+$2, t0+$3]], "note":"$F 구간 (bag 기준 $2–$3 s)", "t_start":t0}, open("$O/levels.json","w"))
PY
$P s4_label/label_scans.py $TR $SC $O --every 2 --voxel 0.05 --levels $O/levels.json --level underground 2>&1 | grep -vE "^  |INITIAL" | tail -1
$P s4_label/level_filter.py $O/labeled_5186.las $TR $O/levels.json $O/level_5186.las | tail -1
$P s5_vector/vectorize2.py $O/level_5186.las $TR $O/aisle.gpkg --parking drop --min_width 2.0 --traj_r 30 2>&1 | grep -v Warning | tail -1
$P s5_vector/parking_layers.py $O/level_5186.las $O/level_5186_floor.npz $O/aisle.gpkg $O/parking.gpkg | tail -1
$P s5_vector/regularize_stalls.py $O/parking.gpkg $O/parking_reg.gpkg --drivable $O/aisle.gpkg | tail -2
$P s7_lanelet/make_parking_map.py $O/aisle.gpkg $O/parking_reg.gpkg $O/level_5186.las $O/level_5186_floor.npz $TR $O/levels.json $O/map 2>&1 | grep -E "^lanelet|parking_space|Error|error" | head -4
chown -R 1000:1000 ug2
echo "$F done"
