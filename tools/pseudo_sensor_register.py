# 수정(2026-11-17): 사용자 지시 "언어 토큰이 LiDAR와 Radar 3D 정보를 생성하게 해야 한다" — configs/nuscenes/pseudo_sensor/ 의
#   custom_imports 가 부르는 등록 모듈. tools/sensor_tokens_register.py 와 같은 이유로, 이미 올라온 플러그인 이름을 따라 import 한다
#   (두 이름으로 두 번 등록하면 mmcv 레지스트리 KeyError). 증류(선택)에 쓰는 SensorBEVTokenizer 도 함께 등록한다.
import importlib
import sys

_base = "mmdet3d_plugin" if ("mmdet3d_plugin" in sys.modules and "projects.mmdet3d_plugin" not in sys.modules) \
    else "projects.mmdet3d_plugin"
importlib.import_module(_base + ".models.encoder.sensor_tokens")
importlib.import_module(_base + ".models.pseudo_sensor")
