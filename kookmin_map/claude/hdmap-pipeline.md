# 국민대 HD map 제작 파이프라인 (사용자 지정, 2026-11-20)

0. 좌표계와 기준 레이어 (QGIS): CRS EPSG:5186 고정, 정사영상·수치지도 로드. 산출물 QGIS 프로젝트(.qgz)
1. 데이터 수집과 캘리브레이션: ROS2 bag(LiDAR, IMU, RTK-GNSS). T_lidar_imu extrinsic 과 시간 동기 확인. 산출물 ROS2 bag
2. LiDAR SLAM (GLIM): glim_ros + glim_ext(GNSS). config(토픽, extrinsic, GPU 모듈) → glim_rosbag. offline_viewer 로 loop closure 보정, 점군 export. 산출물 GLIM 덤프, PLY, trajectory
3. Georeference: evo 로 trajectory 를 RTK 에 Umeyama 정렬 → 변환 행렬. PDAL 로 점군 변환 → EPSG:5186 COPC(.laz). QGIS 에서 정사영상과 20 cm 이내 확인. 산출물 COPC, 변환 행렬
4. 3D auto labeling: Patchwork++ 지면 분리. 노면표시 = 지면 점 intensity thresholding + 클러스터링. 경계석·객체 = scan 단위 semantic seg(PTv3 등) → pose 로 누적 → voxel voting. 산출물 라벨 점군
5. BEV 래스터와 벡터화: PDAL writers.gdal 5~10 cm GeoTIFF (intensity, semantic, height). 클래스 마스크 skeletonize → polyline fitting → simplify. (데이터가 쌓이면 MapTR 계열.) 산출물 GeoPackage: lane_divider, road_boundary, crosswalk, stop_line
6. 검수와 편집 (QGIS): 정사영상·GeoTIFF·GPKG 겹쳐 vertex 수정, Topology Checker. 산출물 검수된 GPKG
7. HD map 출력: 좌우 경계선 짝지어 lanelet 생성, lat/lon 변환 → Lanelet2 OSM, validation. 산출물 lanelet2.osm

맵 최신화 루프: 새 주행 데이터로 1~5 재실행 → 기존 GPKG 와 비교 → 차이 큰 영역만 6~7 갱신.

## 이 저장소에서의 구현 위치 (2026-11-20 구현, 1 파일(150 s) 구간으로 검증)

모두 `sv` 컨테이너의 `sonata/slam/.venv` 로 실행. 좌표는 EPSG:5186 축약(x−199000, y−556000), 산출물은 `sonata/hdmap/<단계>/`.

| 단계 | 스크립트 | 비고 |
|---|---|---|
| 1 | `s2_glim/make_glim_bag.py BAG_DIR OUT.mcap` | arntek 커스텀 bag → `/velodyne_points` 그대로 + `/imu`(sensor_msgs/Imu, GPS 시각→기록기 시계 +4.8 ms) + `/gnss`(PoseWithCovarianceStamped, **INS 원점** 5186 좌표, RTK fixed 만 5 Hz). 전체 16.8 GB, 약 25 분 |
| 2 | `s2_glim/make_config.py` → `config_sonata/`; `glim_env.sh` + `$GLIM_ROSBAG bag --ros-args -p config_path:=… -p auto_quit:=true -p dump_path:=…` | 이미지 `sv-glim:humble`(`docker/glim.Dockerfile` = koide3/glim_ros2 + glim_ext GNSS + rosbag2 mcap). 호스트 NVIDIA 라이브러리 자동 업그레이드(2026-11-20 06:57, 580.173→580.178, 커널 모듈 불일치)로 새 컨테이너는 GPU 를 못 받아, 런타임을 `glim_rt/` 로 꺼내 **sv 컨테이너 안에서** 실행(재부팅 전까지 sv/carla 컨테이너 재시작 금지) |
| 3 | `s3_georef/make_ref_traj.py sonata/slam/data OUT` (RTK-INS 기준 궤적 TUM: 라이다/INS 원점), `georef.py DUMP REF.tum SCANS OUT` (Umeyama SE3 → `T_5186_world.json`, `traj_5186.tum`, deskew 누적 `map_5186.las`), `pdal_copc.sh IN.las OUT` (호스트, pdal/pdal 이미지 → COPC + BEV intensity/height GeoTIFF; 컨테이너 PDAL 2.3 은 COPC 미지원) | 테스트 구간: RTK 대비 RMSE 0.24 m(GNSS prior 가 붙기 전 초반 40 s 0.3~0.5 m, 이후 ~0.1 m) |
| 4 | `s4_label/label_scans.py traj_5186.tum SCANS OUT` (Patchwork++ 지면, 거리별 intensity 중앙값+MAD 로 노면표시, 지면 대비 높이로 low(연석)/object/high, voxel 다수결 → `labeled_5186.las` classification 1~5), `render_bev.py` | PTv3 semantic seg 는 아직 미적용(기하 규칙 대체). 연석(low) 은 나무 밑동·주차 차량 하부도 포함돼 노이즈 큼 |
| 5 | `s5_vector/vectorize.py labeled.las out.gpkg` (marking 래스터 → skeleton → polyline → lane_divider / stop_line / crosswalk / marking_other; road_boundary = low 클래스 skeleton) | 1 차 자동 결과. 검수 전 |
| 6 | `s6_qgis/add_hdmap_layers.py OUT.qgs --copc … --tif … --gpkg …` (호스트 PyQGIS; kookmin.qgs 에 'HD map' 그룹 추가) | 호스트 QGIS 3.22 는 COPC 점군 레이어 미지원(3.26+ 필요) → GeoTIFF·GPKG 만 추가됨 |
| 7 | 기존 `sonata/map/tools/make_lanelet2.py` (roads.json 중심선 기반). GPKG 좌/우 경계 짝짓기 버전은 TODO | |
| 8 | `s8_hipad/make_map_infos.py OUT.pkl --gpkg … --osm lanelet2_map.osm --las labeled.las` | HiP-AD `b2d_map_infos.pkl` 구조(타운 단위 월드 polyline; 프레임별 crop·20점 resample 은 HiP-AD 가 런타임에 수행) |
| 8 | `s8_hipad/make_frame_infos.py traj_5186.tum cams.npz calib.yaml OUT [--can]` → `<folder>_infos.pkl`, `frames.json`; `extract_images.py BAG frames.json OUT_ROOT` | B2D 프레임 info(10 Hz): ego pose/속도/가속/yaw rate, 6 카메라 cam2ego·intrinsic(1280×720 원본), world2lidar, command(궤적 30 m 앞 yaw 변화)·command_xy(월드). gt_boxes 등은 빈 배열(3D box auto label 은 별도). HiP-AD 의 target_point 변환(R(−(yaw−π/2)))·미래 궤적(world2lidar) 으로 검증: 직진 시 (−0.2, 29.8) |
| 전체 | `bash sonata/hdmap/run_full.sh [DUMP] [VER]` | GLIM 덤프 이후 3~8 단계 일괄 |

### GLIM 설정에서 찾은 것
- `T_lidar_imu` = inv(`T_ins_lidar`(장착 pitch/roll −1°, INS_DX 1.0 m)) = t(0.508, 0.009, −0.795), 회전 ≈ x축 180°(INS z 아래).
- glim_ext `libgnss_global.so` 는 IMU 프레임 submap 원점에 translation prior 를 걸고 IMU-GNSS 변환을 무시 → `/gnss` 에 **INS 원점** 좌표를 줘야 함(라이다 원점을 주면 0.94 m 잔차). 기본 `prior_inf_scale` 1e3 은 VGICP 팩터 대비 너무 약함 → 1e9 (RTK 1~2 cm 를 사실상 고정). 정렬 초기화(`min_baseline` 30 m) 이전 submap 에는 prior 가 안 붙음.
- VLP-32C 점 시각은 −0.049~0 s(스캔 끝 기준). GLIM 이 프레임 stamp 를 그만큼 앞당겨 처리하므로 그대로 둠.

### HiP-AD 지도 클래스 (사용자 메모와 다른 점)
HiP-AD B2D 설정의 `map_class_names` 는 `Broken / Solid / SolidSolid / Center`(CARLA 차선 표시 타입 + 차로 중심선)이고 divider/boundary/ped_crossing(MapTR) 이 아니다. 변환기는 lanelet 중심선→Center, 경계선·lane_divider→Solid(점선이면 Broken), road_boundary→Curb, crosswalk→Crosswalk, stop_line→StopLine 으로 저장하며, Curb/Crosswalk/StopLine 은 `map_class_names` 를 늘리지 않으면 학습에 쓰이지 않는다.


## 전체 bag 결과 (2026-11-20)

- GLIM 2차(메모리 축소 설정): 840 submap / 38,650 프레임, cudaError 없음. RTK-fixed 구간 대비 `traj_imu` (GNSS prior 프레임, 정렬 없음) RMSE 0.114 m, 중앙값 0.042 m; 200 s 창별 평균 0.04–0.10 m. 지하 구간은 INS 가 드리프트하지만 GLIM 은 루프 폐합.
- georef: 16,266 쌍 RMSE 0.141 m (xy 0.137, z 0.030), p95 0.21 m, max 5.4 m(RTK 오판 추정). 점군 1.28억 점(0.05 m voxel, every 2). COPC 616 MB, GeoTIFF(0.10 m) 72 MB.
- **지상/지하 분리 필요**: 765–1800 s 와 1865–1948 s 는 지하주차장(RTK 공백, z 125–133 m). 2.5D BEV 에 주차장 바닥선·기둥이 지상과 겹쳐 노면표시/경계가 뒤섞인다 → `s3_georef/make_levels.py` 로 `levels.json`, `label_scans.py --levels … --level surface|underground`. 지상 지도 = `s4_label/surface`, GPKG 는 지상만.
- 노면표시 추출 변경: 스캔별 intensity 라벨 대신 지면 평균 intensity 래스터의 white top-hat(1 m) → `--mark_dI 18`. (스캔 라벨 방식은 전체 지도에서 marking_other 2개만 남았음.)
- 호스트 QGIS 3.22: COPC 점군 레이어 미지원 → `.qgs` 에는 GeoTIFF·GPKG 만. 점군은 CloudCompare 나 QGIS ≥3.26 으로.
- 지상 지도 검수(`s4_label/surface/cmp_roads.png`, `s5_vector/surface_overlay*.png`): 기하는 정사영상과 일치(도로 가장자리·화단 연석이 겹침). 그러나 의미 라벨은 아직 거칠다 — 스캔별 intensity "marking" 이 화단·잔디·수목에 대량 오검출, 연석(road_boundary) 은 높이 <0.5 m 물체 전부(주차 차량 하부·관목)를 포함해 1,845 조각, stop_line 246 은 대부분 짧은 가로 조각 오분류, 점선 중앙선은 벡터화가 드문드문. → 다음 개선: PTv3 류 점군 분할 또는 정사영상 보조 분류, 연석은 높이 단차(0.08–0.25 m) 기반, 횡단 조각은 길이·간격 조건 강화. 현재 HiP-AD 용 pkl 은 Lanelet2 OSM 의 Center/Solid 가 주 입력이고 GPKG 계층은 보조.

## v2 벡터화 + 7단계 lanelet 보정 (2026-11-20 저녁)

- `s5_vector/vectorize2.py` (run_full.sh 기본): **주행가능영역(drivable) 기반**. 지면 셀에서 '장벽' 셀(low 점 ≥ 지면 점: 연석면·관목·기둥, 또는 비지면만 있고 지면 거의 없음: 주차 차량·벽)과 급경사를 뺀 연결요소 중 궤적이 지나는 것. 지나가는 차량은 다른 시점에 그 아래 지면이 보이므로 장벽이 아니다(동적 물체 처리). 지면 z 는 pass 간 5–13 cm 층이 져(georef/SLAM z 잔차) 연석 높이 단차 검출은 못 쓴다 → 기울기는 급경사 제거(0.35)에만.
  - road_boundary = drivable 외곽선, `kind` = curb(바깥 높이 단차 ≥ 5 cm) / obstacle / flat; 측정 범위 끝(edge)은 제외. 결과 지상 drivable 13,671 m², 경계 493 (curb 249, obstacle 240).
  - 노면표시 = drivable 내부의 스캔별 intensity 라벨(class 2) 셀 비율 ≥ 0.15 (+top-hat 보조). 진행방향 조각은 1.25 m 버퍼로 묶어 lane_divider(`dashed` 속성; 폭 > 0.4 m 또는 각 편차 > 15° 지그재그 묶음은 제외). 캠퍼스 도로는 차선 표시가 거의 없고, 라벨 BEV 의 동심원 호는 라이다 링 artefact 다 → lane_divider 14, stop_line 2 뿐. 횡단보도는 간선도로 교차로(1830 s 부근)에서 일부만.
- `s7_lanelet/refine_lanelets.py`: 기존 Lanelet2 OSM 의 **right(바깥) 경계**만 라이다 curb/obstacle/lane_divider 선에 맞춰 법선 방향으로 이동(±2.5 m 탐색, ±4 노드 중앙값 평활, 지지율 ≥ 0.5 인 way 만, 공유 노드 고정). 60 way 중 20 이동, 중앙 오프셋 중앙값 0.91 m (OSM 고정 차로폭보다 실제 도로가 넓음). 출력 `s7_lanelet/v<VER>/{lanelet2_map.osm, refine_report.csv, lanelets_refined.gpkg(left/right/_orig), overlay_grid.png}`. **~/autoware_data 에는 설치하지 않음**(검수 후 수동 복사).
- 검수 QGIS: `s6_qgis/kookmin_hdmap_v<VER>.qgs` 에 v2 GPKG(drivable 포함) + lanelets_refined 레이어.
- HiP-AD pkl 은 보정 OSM + v2 GPKG 로 재생성 (`b2d_map_infos_kookmin_v2026-11-20.pkl`).
- 남은 한계/다음: (1) drivable 이 연석 없는 광장·보도로 새는 곳(궤적 횡거리 제한 또는 ortho 보조로 자를 것), (2) 노면표시는 간선도로에서만 유의미 — 정사영상 기반 표시 추출 병행 검토, (3) 지하주차장 지도는 `--level underground` 로 별도(미실행), (4) pass 간 z 층 문제는 GLIM 에서 z 방향 GNSS prior 강화(prior_inf_scale z 1e8→1e9) 또는 georef 후 pass 별 z 정합으로 개선 가능.

## drivable 재정의: RGB 로 확인된 도로만 (2026-11-20 밤)

- 요구: drivable = 실제 차량이 다니는 아스팔트/시멘트 도로만. 보행 공간과 차량 폭보다 좁은 곳은 주행불가.
- 영상 분할 `s4_label/seg_images.py` (hipad venv, GPU1): 6 캠 JPEG 을 지상 구간에서 1 Hz 샘플(4,878장) → **Mapillary Vistas Mask2Former Swin-L** (`facebook/mask2former-swin-large-mapillary-vistas-semantic`, transformers 4.40.2 를 /opt/hipad-venv 에 추가; torch 1.13 그대로). bag 은 야간·우천(렌즈 물방울)인데도 Road/Sidewalk/Curb/Person 구분이 됨; Cityscapes SegFormer-B2 는 야간에서 조각남(비교 `seg_sample_*/preview`). 클래스 id PNG 1/2 해상도, `seg_meta.json` 에 road/nonroad 그룹(road = Road, Lane Marking, Crosswalk, Manhole, Service Lane, Parking …; nonroad = Sidewalk, Curb, Curb Cut, Pedestrian Area, Bike Lane, Terrain, Vegetation, Building …; 차량·사람·하늘 등은 '기타' 로 비율에서 제외). 약 20 분.
- BEV 투표 `s4_label/rgb_bev_vote.py`: 라이다 지면 셀(0.2 m) 중심을 각 영상에 투영(영상 시각 = stamp − 노출 보정 87/125 ms, GLIM georef 포즈 보간, plumb_bob 왜곡), 가림은 지면 +0.5 m 이상 비지면 복셀의 깊이 버퍼(4 px)로 처리. 지면 셀 83% 에 표가 붙음(4 분). 궤적 위(확실한 도로) 셀의 nonroad 표 비중 28% (야간 잡음) → `--road_min 0.45` 선택(궤적 셀 92% 통과).
- `vectorize2.py --rgb_votes … --road_min 0.45 --min_width 2.0`: 라이다 drivable(13,671 m²) ∧ RGB road(≥0.45, 표 ≥3) = 7,339 m² → 지름 2 m 열림(차량 폭 미만 통로 제거) 6,741 m². 광장·보도 누수 대부분 제거(`s5_vector/v3_cmp.png` 좌 v2 / 우 v3). 경계 218 (curb 63, obstacle 99, flat 56 = RGB 로 잘린 곳).
- 결과물(지상, 2026-11-20): `s5_vector/kookmin_hdmap_v2026-11-20.gpkg` (= v3), `s7_lanelet/v2026-11-20/` (right 경계 16/60 이동, 중앙 0.84 m), `s8_hipad/b2d_map_infos_kookmin_v2026-11-20.pkl` (Center 60, Solid 121, Broken 2, Curb 218, Marking 19), `s6_qgis/kookmin_hdmap_v2026-11-20.qgs`. `run_full.sh` 에 seg → vote → vectorize2(RGB) 단계 포함(`MIN_WIDTH=`, `BAG=`).
- 지하주차장(주차 실험용) 지도는 추후: `label_scans.py --level underground` + 동일 체인(영상 분할은 지하 조명 조건 확인 필요).

## 2026-11-20 밤 결정 사항 반영
- **야간 영상은 GT 라벨링 제외**: `make_frame_infos.py --daylight 5` (태양 고도 기준, NOAA 근사). 2026-11-17 bag 은 전 구간 고도 −14.5..−8.3° → 프레임 GT 0 개. 이 bag 은 지도 전용이고 HiP-AD 프레임 GT 는 주간 bag 에서 만든다 (`run_full.sh` 는 `DAYLIGHT=5` 로 켬).
- **주차 레인은 도로에 포함**: `vectorize2.py --parking keep`(기본). 지면이 안 보이는 차량 높이(0.3–2.3 m, high 점 없음) 비지면 덩어리(3–120 m²)가 drivable 3 m 이내면 포함 후 1 m 닫기. 7,339 → 7,934 m², 폭 2 m 열림 후 **7,484 m²** (v4 = `kookmin_hdmap_v2026-11-20.gpkg`). 비교 `s5_vector/v4_cmp.png` (좌 v3, 우 v4).
- **노면표시는 보류**: 데이터셋이 쌓이면 축적. 현재 lane_divider 4, marking_other 89 는 참고용.
- 최종(지상): 경계 216 (curb 69, obstacle 102, flat 45), lanelet right 경계 16/60 이동(중앙 0.66 m), HiP-AD pkl Center 60 / Solid 122 / Broken 2 / Curb 216 / Marking 33.

## 검수 → 설치 (2026-11-20 밤)
- 1차 보정(curb+obstacle+lane_divider, 폭 제한 없음)은 lanelet 12개가 폭 1.1–2.2 m 로 좁아지는 등 과이동(최대 2.5 m) → `refine_lanelets.py` 에 제한 추가: `--kinds curb`(연석선만), 짝 경계까지 폭 `--w_min 2.8 --w_max 4.5`, 평활 프로파일 이탈 `--dev_max 0.5` 노드 제거, 양끝 밖은 0 으로 수렴. 결과: 60 way 중 3개만 이동(중앙 0.41 m), lanelet 60개 모두 유효, 폭 2.93–4.44 m, 경로 r5_fwd→r7a_bwd 동일, routable 281/462 (원본과 같음). 자동 검수 스크립트 `s7_lanelet/check_refined.py` → `check.csv`.
- **설치**: `~/autoware_data/maps/Kookmin/lanelet2_map.osm` ← 보정본 (원본 백업 `lanelet2_map_orig_20261120.osm`). `Kookmin_carla`(평지 CARLA 용) 는 별도 생성물이라 건드리지 않음. 라이다 연석선이 짧고(69개) 지지율이 낮아 보정 효과는 보수적; 연석 검출이 늘면 재실행.
- QGIS 육안 검수는 `s6_qgis/kookmin_hdmap_v2026-11-20.qgs` 로 (drivable, road_boundary, lanelet left/right 전후, 지상 GeoTIFF).

## 논문용 단계별 자료 (2026-11-20)
- `sonata/hdmap/paper/kookmin_hdmap_stages.pdf` (A4 8쪽, 한글 본문·표·Fig.1–9). 그림 단독본 `paper/figs/figN_*.pdf`(벡터)·`.png`(300 dpi), 수치 `paper/stats.json`, `stats_carla.json`.
- 재생성: sv 컨테이너 `sonata/slam/.venv/bin/python sonata/hdmap/paper/make_figures.py` (`SKIP_LAS=1` 이면 Fig.3–5 생략) → `bash -ic 'python3 sonata/hdmap/paper/fig9_carla.py'` (lanelet2) → 호스트 `python3 sonata/hdmap/paper/build_pdf.py` (reportlab, `paper/fonts/NanumGothic*.ttf`). Nanum 에 U+2212(−) 없음 → 본문은 '-' 사용.
- drive_log.py 의 t 는 벽시계 시간(시뮬은 실시간의 ~0.36배). r5_fwd→r7a_bwd 경로 길이는 ≈0.69 km (이전 "1.7 km" 표기는 오류).

## 지하주차장 지도 (2026-11-20)
- `s4_label/level_filter.py` → `underground/level_5186.las` + `_floor.npz` (바닥 격자: 주행한 층만, 천장·아래층 유령 제거)
- `s5_vector/vectorize2.py level_5186.las … kookmin_parking_ug_v1.gpkg --parking drop --min_width 2.0 --traj_r 30` (통로)
- `s5_vector/parking_layers.py level.las floor.npz aisle.gpkg OUT_parking.gpkg`: 주차선이 LiDAR 로 안 보이고 나란한 차량이 한 덩어리로 붙어서,
  주차면은 통로 가장자리(단순화 1.5 m, 변 ≥ 5 m)를 따라 바깥쪽에 2.5×5.0 m 칸을 배치하고 차체 높이(바닥 위 0.5–1.5 m) 점유율로 점유/빈 칸을 정함 → 360 칸(점유 354). 확인 그림 `s5_vector/overlay_parking.py` → `parking_ug_overlay.png`
- `s7_lanelet/make_parking_map.py` → `s7_lanelet/Kookmin_parking/` (lanelet2_map.osm: parking_lot 1 개 11,968 m², parking_space 360, 진입 105 m / 진출 123 m lanelet; pointcloud_map.pcd 4.2M 점; Kookmin 과 같은 원점). 진입·진출 궤적은 후진 구간 제거 + 1 m 재표본 + σ 3 m 평활 (안 하면 lanelet 연결이 끊김). lanelet 태그는 `participant:vehicle` (밑줄 표기면 canPass False). 미리보기 `preview.png`. Autoware 설치·주행 검증은 아직.
- **버그 수정**: `vectorize2.py` 가 drivable 의 구멍(섬)을 별도 폴리곤으로 쓰던 문제 → RETR_CCOMP 계층으로 구멍 포함. 지상 GPKG(v2/v3/v4/v2026-11-20) 재생성, 구버전은 `s5_vector/old_holebug/`. 면적 v2 13,453 / v3 6,619 / v4 7,369 m², 논문 PDF 재생성. Kookmin_carla lanelet 은 GPKG 가 아니라 별도 경로라 영향 없음.
- **psim 주차 시험 (2026-11-23)**: `bash scripts/run_psim.sh Kookmin_parking` → `python3 sonata/map/tools/psim_parking.py [--near X Y] --engage --log logs/parkN.csv`.
  진입로 끝 근처 칸: 진입 80 m 주행 → 정지 후 Parking 시나리오 전환 → freespace(A*) 전·후진 → ARRIVED 106 s, 오차 0.08 m / 2.9° (`logs/park2.csv`).
  고친 것: (1) 목표는 base_link(뒷차축) → 칸 중심에서 (wheel_base+front_oh−rear_oh)/2 = 1.35 m 뒤로, (2) parking_lot 을 칸 바깥 1 m 확장(`--lot_margin`; 칸 5.0 m < 차량 4.89+여유 0.8 m), 둘 다 안 하면 "Invalid start or goal pose".
  한계: 통로 안쪽 깊은 칸(진입로 끝에서 ~78 m)은 "The planned route is empty" — mission planner 가 목표 근처 lanelet 을 못 찾고, costmap 도 70×70 m. 통로 lanelet 망이 필요.
- **통로 차선망 (2026-11-23)**: `s7_lanelet/aisle_graph.py`(통로 폴리곤 → skeleton 그래프, spur 8 m 제거, 4 m 안 교차점 병합) + `make_parking_map.py` 3b.
  엣지마다 우측통행 양방향 차선(2.75 m, 중심선 공유, `offset_curve` 로 급커브 안쪽 겹침 방지), 교차점 7 m 앞에서 끊고 베지어 연결(회전 ≤110°, U턴 없음; 막다른 통로는 들어가는 방향만), 10 m 단위 분할.
  진입·진출 궤적은 통로 중심선 4 m 안에서 노드로 붙이고 끝 12 m 를 옆으로 서서히 이동(꺾이면 비상정지). 높이는 바닥 격자 중앙값 9 + σ4 m 평활·쌍선형 보간(원격자는 최대 2 m 단차 → 시뮬레이터 경사로 급정지).
  결과: lanelet 304 (통로 169, 연결 120), 진입에서 통로 164/169 도달. psim 주차 4/4 성공: 진입 근처 72 s, 본관 북 108 s, 본관 안쪽 122 s, 남쪽 별관(18% 경사로 포함 262 m) 171 s, 오차 ≤0.13 m / 5°. 그림 `Kookmin_parking/preview_lanes.png`.
  **Autoware 설정**: `scripts/parking_tune.sh apply|restore` — behavior_path 정적 주행가능영역 확장 0.8 m (`drivable_area_*_bound_offset`, 원본 *.orig). 없으면 교차점 회전에서 path_optimizer 가 "주행가능영역 밖" 정지점 삽입. `run_psim.sh` 가 *parking* 맵이면 apply, 아니면 restore; `run_autoware.sh` 는 시작 시 restore.
  진단 스크립트: `logs/drive_rec.py`(속도·피치·제어·궤적 목표속도), `logs/plan_probe3.py`(단계별 궤적 끝·속도0 지점).
- **교내+주차장 합친 지도 (2026-11-23)**: `s7_lanelet/merge_campus_parking.py CAMPUS PARKING OUT` → `~/autoware_data/maps/Kookmin_campus_parking` (lanelet 366, 점 11.5 M).
  같은 원점·높이 기준이라 좌표 그대로. 주차장 id +100000. entry_0 시작이 놓인 교내 r5_bwd 를 그 지점에서 나눠(r5_bwd_a → entry_0), exit_7 끝이 놓인 r5_fwd 를 나눔(exit_7 → r5_fwd). 경계 이동 ≤1.6 m, 10 m 에 걸쳐 섞음.
  교내 lanelet 62 중 48 이 주차장 진입 가능(나머지 14 는 원래 지도 가장자리 막다른 차선). psim: r1_fwd(북서 끝)→남쪽 별관 칸 232 s 0.01 m, r7a_bwd(동쪽)→본관 칸 225 s 0.12 m. `run_psim.sh Kookmin_campus_parking` (이름에 parking → parking_tune 자동 적용).
- **CARLA 교내→주차장 주차 (2026-11-24)**: `merge_campus_parking.py ~/autoware_data/maps/Kookmin_carla Kookmin_parking Kookmin_carla_parking --flat --pcd campus` + xodr 복사 + `make_carla_parking_props.py`(주차장 위 건물 정육면체 153·소품 112 제거, 바닥판 재배치).
  CARLA: `logs/start_carla2100.sh` 후 `LOC_GT=true MAX_VEL=3.0 OBJECTS=none AW_TM_VEHICLES=0 CARLA_HOST=localhost CARLA_PORT=2100 LITE=S1 bash scripts/run_autoware.sh Kookmin_carla_parking tf`,
  `python3 sonata/map/tools/psim_parking.py --map /root/autoware_data/maps/Kookmin_carla_parking/ --start r7a_bwd --near 110 -140 --engage --sec 2700 --stuck 150`.
  결과: r7a_bwd → 주차장 → 본관 칸 ARRIVED 786 s(벽시계), 0.50 m / 8.0° (logs/carla_park7.csv). 통로 출발 단독 0.53 m / 6.4°.
  필요했던 수정: interface 사본(`patch_carla_interface.py`) — gear_cmd→VehicleControl.reverse·GearReport(설치본 후진 미지원), 조향 보고 FL·FR 평균(FL 만이면 큰 조향에서 +20% → PID 가 조향 수렴 대기로 출발 안 함), 후진 throttle ×`AW_REV_GAIN`(3).
  `parking_tune.sh`(이름에 parking 이면 run_psim/run_autoware 자동): freespace th_arrived_distance_m 0.5→1.0(전환점 앞 0.8 m 이탈 정지 교착), waypoints_velocity 5→3 km/h(후진 추종).
