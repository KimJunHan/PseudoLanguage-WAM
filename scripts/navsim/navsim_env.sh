# 수정(2026-11-01): 사용자 승인("개발도구 설치하고 누플랜 받아두자") — NAVSIM devkit 채점 환경 변수(source 해서 쓴다).
#   env   : /home1/irteam/data-vol1/anaconda3/envs/navsim (python 3.9, navsim 2.0.0 editable, nuplan-devkit v1.2 @ce3c323, torch 2.0.1+cpu)
#   devkit: /home1/irteam/data-vol1/src/navsim_ref @0a380a9 (navsim main = v2 EPDMS; docs/benchmark_prep.md §2.1 기준 커밋)
#   데이터: /home1/irteam/data-vol1/datasets/navsim/{maps, openscene/{navsim_logs,sensor_blobs}/{test,trainval} (링크), exp}
#           (repo data/navsim/{maps,openscene,exp} 는 같은 곳을 가리키는 링크)
#   CPU 전용: GPU 4장은 학습 중 → CUDA_VISIBLE_DEVICES="" 고정. 러너 워커 수는 worker.threads_per_node 로 제한할 것(≤16).
#   사용: source scripts/navsim/navsim_env.sh   (셸 프로파일은 건드리지 않는다)
NAVSIM_ENV=/home1/irteam/data-vol1/anaconda3/envs/navsim
export NAVSIM_PY=$NAVSIM_ENV/bin/python
export PATH=$NAVSIM_ENV/bin:$PATH
export PYTHONNOUSERSITE=1
export CUDA_VISIBLE_DEVICES=""
export NAVSIM_DEVKIT_ROOT=/home1/irteam/data-vol1/src/navsim_ref
export NUPLAN_MAP_VERSION=nuplan-maps-v1.0
export NUPLAN_MAPS_ROOT=/home1/irteam/data-vol1/datasets/navsim/maps
export OPENSCENE_DATA_ROOT=/home1/irteam/data-vol1/datasets/navsim/openscene
export NAVSIM_EXP_ROOT=/home1/irteam/data-vol1/datasets/navsim/exp
# 로컬에서 새로 만든 navtest 지표 캐시(이전 /mnt/nas2 경로 캐시는 이 서버에 없음)
export NAVSIM_METRIC_CACHE=$NAVSIM_EXP_ROOT/metric_cache_navtest
# cv2: devkit 핀 opencv-python 4.9.0.80 은 libGL/libX11 이 필요한데 이 서버엔 없다(sudo 없음) → navsim env 에서만
#   같은 버전의 opencv-python-headless==4.9.0.80 으로 교체(API 동일, GUI 함수만 없음). LD_LIBRARY_PATH 우회 불필요.
# OpenBLAS 커널 고정(필수): numpy 1.23.4 번들 OpenBLAS 0.3.20 은 이 CPU(Xeon Platinum 8462Y+)를 Cooperlake 로 잡고, 그 DGEMM 이
#   틀린 값을 낸다(models/loader/pipelines/loading_points.py _BLAS_NOTE 와 같은 문제). 2026-11-01 실측: 기본 커널로 만든 지표 캐시는
#   10-19 기준 캐시(NAS timing_20261019/metric_cache_navtest_20tok) 대비 PDM-Closed 궤적이 20개 중 16개에서 최대 31.7 m 어긋남,
#   SkylakeX 로 고정하면 20개 모두 비트 단위 동일. 캐시 생성·채점 모두 이 값으로 돌릴 것.
export OPENBLAS_CORETYPE=SkylakeX
