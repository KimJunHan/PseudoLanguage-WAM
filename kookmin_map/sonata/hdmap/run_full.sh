#!/bin/bash
# GLIM 덤프(dump_full) 이후 3~8단계 일괄 실행 (호스트에서; 파이썬 단계는 sv 컨테이너, PDAL 은 pdal/pdal 이미지, QGIS 는 호스트)
#   bash sonata/hdmap/run_full.sh [DUMP=sonata/hdmap/s2_glim/dump_full] [VER=$(date +%Y-%m-%d)]
set -e
SV=/home/user/sv; DUMP=${1:-sonata/hdmap/s2_glim/dump_full}; VER=${2:-$(date +%Y-%m-%d)}; H=sonata/hdmap
run() { (cd $SV && docker compose exec -T sv bash -ic "cd /workspace/sv && $1" 2>&1 | grep -v 'terminal process group\|no job control\|tcsetattr'); }
PY=sonata/slam/.venv/bin/python
run "$PY $H/s3_georef/georef.py $DUMP $H/s3_georef/ref_rtk_fixed.tum sonata/slam/data/scans $H/s3_georef/full --every ${EVERY:-2} --voxel 0.05 | grep -v '^  '"
# 지상/지하 분리: RTK fixed 공백(>3 s) 구간 = 지하주차장 → levels.json; 지상 지도는 지하 스캔을 뺀다 (지하는 --level underground 로 별도)
run "$PY $H/s3_georef/make_levels.py $H/s3_georef/full/traj_5186.tum $H/s3_georef/ref_rtk_fixed.tum $H/s3_georef/full/levels.json"
run "$PY $H/s4_label/label_scans.py $H/s3_georef/full/traj_5186.tum sonata/slam/data/scans $H/s4_label/surface --every ${EVERY:-2} --voxel 0.05 --levels $H/s3_georef/full/levels.json --level surface | grep -vE '^  |INITIALIZATION'"
# RGB 의미분할(Mapillary Mask2Former, 6 캠 1 Hz, 지상 구간) → BEV 투표 → drivable 을 '영상에서 확인된 도로' 로 제한 + 차량 폭(2 m) 미만 통로 제거
[ -d $H/s4_label/seg ] || run "CUDA_VISIBLE_DEVICES=1 /opt/hipad-venv/bin/python $H/s4_label/seg_images.py ${BAG:-sonata/map/in_door_kookmin_sonata_bag/20261117_180007} $H/s4_label/seg --model mapillary --hz 1 --levels $H/s3_georef/full/levels.json 2>&1 | grep -vE 'Warning|warn|it/s' | tail -n 1"
run "$PY $H/s4_label/rgb_bev_vote.py $H/s4_label/surface/labeled_5186.las $H/s3_georef/full/traj_5186.tum $H/s4_label/seg $H/s4_label/surface/rgb_votes.npz 2>&1 | grep -v Warning | tail -n 1"
run "$PY $H/s5_vector/vectorize2.py $H/s4_label/surface/labeled_5186.las $H/s3_georef/full/traj_5186.tum $H/s5_vector/kookmin_hdmap_v$VER.gpkg --rgb_votes $H/s4_label/surface/rgb_votes.npz --min_width ${MIN_WIDTH:-2.0} --parking ${PARKING:-keep} 2>&1 | grep -v Warning | tail -n 4"
# 7단계: 기존 Lanelet2 (ortho+bag 도로망) 의 바깥 경계를 라이다 연석선에 맞춤 → 보정 OSM + 검수 GPKG + report
run "$PY $H/s7_lanelet/refine_lanelets.py ${OSM_IN:-/root/autoware_data/maps/Kookmin/lanelet2_map.osm} $H/s5_vector/kookmin_hdmap_v$VER.gpkg $H/s7_lanelet/v$VER 2>&1 | grep -v Warning"
run "$PY $H/s8_hipad/make_map_infos.py $H/s8_hipad/b2d_map_infos_kookmin_v$VER.pkl --gpkg $H/s5_vector/kookmin_hdmap_v$VER.gpkg --osm $H/s7_lanelet/v$VER/lanelet2_map.osm --las $H/s4_label/surface/labeled_5186.las 2>&1 | grep -v Warning"
run "$PY $H/s8_hipad/make_frame_infos.py $H/s3_georef/full/traj_5186.tum sonata/slam/data/cams.npz sonata/sonata_6cam_calib.yaml $H/s8_hipad/full --can sonata/slam/data/can.npz ${DAYLIGHT:+--daylight $DAYLIGHT} | tail -n 2"
run "$PY $H/s4_label/render_bev.py $H/s4_label/surface/labeled_5186.las $H/s4_label/surface/bev_label.png 0.10; chown -R 1000:1000 $H"
cd $SV && python3 $H/s4_label/ortho_crop.py $H/s4_label/surface/bev_label.png.json sonata/map/kookmin_ortho_5186.tif $H/s4_label/surface/ortho_crop.png
run "$PY $H/s5_vector/overlay_full.py $H/s4_label/surface/bev_label.png.json $H/s4_label/surface/ortho_crop.png $H/s5_vector/kookmin_hdmap_v$VER.gpkg $H/s3_georef/full/traj_5186.tum $H/s5_vector/overlay_v$VER 2>&1 | grep -v Warning; $PY $H/s7_lanelet/overlay_lanelets.py $H/s4_label/surface/bev_label.png.json $H/s4_label/surface/ortho_crop.png $H/s5_vector/kookmin_hdmap_v$VER.gpkg $H/s7_lanelet/v$VER/lanelets_refined.gpkg $H/s3_georef/full/traj_5186.tum $H/s7_lanelet/v$VER/overlay 2>&1 | grep -v Warning; chown -R 1000:1000 $H"
cd $SV && bash $H/s3_georef/pdal_copc.sh $H/s3_georef/full/map_5186.las $H/s3_georef/full 0.10 | tail -n 1; mkdir -p $H/s3_georef/surface && bash $H/s3_georef/pdal_copc.sh $H/s4_label/surface/labeled_5186.las $H/s3_georef/surface 0.10 | tail -n 1
QT_QPA_PLATFORM=offscreen python3 $H/s6_qgis/add_hdmap_layers.py $SV/$H/s6_qgis/kookmin_hdmap_v$VER.qgs --tif $SV/$H/s3_georef/surface/bev_intensity_5186.tif --tif $SV/$H/s3_georef/surface/bev_height_5186.tif --gpkg $SV/$H/s5_vector/kookmin_hdmap_v$VER.gpkg --gpkg $SV/$H/s7_lanelet/v$VER/lanelets_refined.gpkg --name "HD map v$VER (auto)" 2>&1 | grep -vE "Warning|QStandardPaths|^\s*$"
echo "done: $H/s3_georef/{full,surface} (COPC/GeoTIFF), $H/s4_label/surface, $H/s5_vector/kookmin_hdmap_v$VER.gpkg, $H/s7_lanelet/v$VER (lanelet2_map.osm 보정본, report), $H/s8_hipad/{b2d_map_infos_kookmin_v$VER.pkl,full/}, $H/s6_qgis/kookmin_hdmap_v$VER.qgs"
