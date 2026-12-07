#!/bin/bash
# LAS(5186) → COPC(.laz, EPSG:5186) + BEV intensity GeoTIFF.  컨테이너의 PDAL 2.3 에는 COPC writer 가 없어 pdal/pdal 이미지 사용 (호스트에서 실행).
#   bash pdal_copc.sh IN.las OUT_DIR [cell_m=0.10]
set -e
IN=$(realpath $1); OUT=$(realpath $2); CELL=${3:-0.10}; mkdir -p $OUT
docker run --rm -u $(id -u):$(id -g) -v $(dirname $IN):/in -v $OUT:/out pdal/pdal:latest bash -c "
pdal translate /in/$(basename $IN) /out/map_5186.copc.laz --writers.copc.a_srs=EPSG:5186 && \
pdal translate /in/$(basename $IN) /out/bev_intensity_5186.tif --writers.gdal.resolution=$CELL --writers.gdal.output_type=mean --writers.gdal.dimension=Intensity --writers.gdal.data_type=float32 --writers.gdal.gdaldriver=GTiff --writers.gdal.default_srs=EPSG:5186 && \
pdal translate /in/$(basename $IN) /out/bev_height_5186.tif --writers.gdal.resolution=$CELL --writers.gdal.output_type=min --writers.gdal.dimension=Z --writers.gdal.data_type=float32 --writers.gdal.gdaldriver=GTiff --writers.gdal.default_srs=EPSG:5186 && \
pdal info /out/map_5186.copc.laz --summary | head -n 30"
ls -la $OUT
