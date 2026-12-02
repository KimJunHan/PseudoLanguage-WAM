# 수정(2026-11-23): 사용자 지시 "nuScenes 인지 향상" — 새 등록 모듈. configs/nuscenes/v2_teacher/stage2/radar_distill/ 의 custom_imports 가 부른다.
#   교사(레이더 토큰 모델) 클래스 SensorTokenSparseDetector·SensorBEVTokenizer 와 학생 래퍼 PerceptionDistillSparseDetector 를 올린다.
#   두 이름(projects.mmdet3d_plugin / mmdet3d_plugin) 이중 등록을 피하는 규칙은 tools/sensor_tokens_register.py 와 같다.
import importlib
import sys

_base = "mmdet3d_plugin" if ("mmdet3d_plugin" in sys.modules and "projects.mmdet3d_plugin" not in sys.modules) \
    else "projects.mmdet3d_plugin"
importlib.import_module(_base + ".models.encoder.sensor_tokens")
importlib.import_module(_base + ".models.sensor_token_detector")
importlib.import_module(_base + ".models.distill")
