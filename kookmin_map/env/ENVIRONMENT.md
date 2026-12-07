# 실행 환경

이 저장소는 Docker Compose로 실행한다. 컨테이너 2개는 아래와 같다.

| 서비스 | 이미지 | GPU | 역할 |
|---|---|---|---|
| `carla` | `carlasim/carla:0.9.15` | GPU0 | CARLA 0.9.15 시뮬레이터 서버 (port 2000; 국민대 월드 실험은 별도 서버 2100 사용) |
| `sv` | `sv-hipad-aw:humble` (`docker/Dockerfile`로 빌드) | GPU1 | ROS 2 Humble + Autoware Universe + HiP-AD venv (`/opt/hipad-venv`) + 강화학습 |

## 검증한 버전 (2026-11-30)
- 호스트: Ubuntu 22.04, NVIDIA RTX 3080 Ti × 2, Docker + nvidia-container-toolkit
- 컨테이너: Ubuntu 22.04.5, Python 3.10.12, CUDA 11.7 (확장 컴파일용) + 베이스 이미지 CUDA 12
- 핵심 패키지: torch 1.13.0+cu117, mmcv-full 1.7.1, mmdet 2.28.2, mmdet3d 1.0.0rc6, flash_attn 2.7.0.post2, numpy 1.23.5, stable_baselines3 2.3.2, gymnasium 0.29.1, carla 0.9.15
- 전체 목록: `env/requirements-hipad-venv.lock.txt` (`pip freeze --local`; 참고용. 설치는 Dockerfile 순서를 따를 것. mmdet3d·flash-attn은 특수 빌드 옵션이 필요하다)
- HiP-AD: https://github.com/nullmax-vision/HiP-AD @ `9610ed83a89145433fe77da04a0077b42013994c`
  체크포인트 `hipad_stage2.pth`(Bench2Drive)는 원 저장소 안내에 따라 받아 `~/hipad_ckpts/`에 둔다 (이 저장소·HF에는 포함하지 않음).

## 처음 설치
```bash
# 1) 호스트 커널 버퍼 (CycloneDDS 필수)
sudo bash docker/install_sysctl.sh
# 2) 이미지 빌드 (flash-attn 소스 빌드로 ~30 분)
docker compose build sv
# 3) 외부 데이터 위치 (docker-compose.yml 의 volumes 참고)
#    ~/hipad_ckpts/hipad_stage2.pth        HiP-AD 체크포인트
#    ~/autoware_data/maps/<Map>/           Autoware·CARLA 지도 (국민대 지도는 HF dataset 에서 받음)
cp env/.env.example .env   # 필요시 값 수정
docker compose up -d
docker compose exec sv bash
```

## 빠른 확인
```bash
python smoke_test.py --dummy                 # 모델 로드 + 검은 영상 추론 (CARLA 불필요)
python tests/test_aw_convert.py              # 좌표 변환 테스트
python3 rl/train_compare.py --algo ppo --seed 0 --steps 20000 --reward_v 6 --mods occl,rlag --eval_eps 2   # RL 스모크
```

## 국민대 CARLA 월드 (실험 S8–S9)
```bash
# CARLA 서버 2100 포트에 국민대 OpenDRIVE + props 월드 로드
AW_CARLA_MAP_DIR=/root/autoware_data/maps/Kookmin_carla_3d python3 scripts/load_kookmin_world.py
```

## HD 지도 파이프라인 (sonata/hdmap)
GLIM SLAM은 별도 이미지(`docker/glim.Dockerfile`), 나머지 단계는 호스트 Python(QGIS/GDAL, laspy, Open3D)과 `sonata/slam/.venv`를 사용했다. 원시 bag(53 GB)과 영상은 개인정보(보행자 얼굴·번호판) 때문에 공개하지 않는다.
