# 수정(2026-11-24): 사용자 지시 "증류 정합 분류 비용을 교사 확률 가중으로(지도·검출), 기존 파일 불변" — 새 등록 모듈.
#   configs/nuscenes/v2_teacher/stage2/radar_distill/*_softmatch.py 의 custom_imports 가 부른다.
#   교사(레이더 토큰 모델) 클래스와 학생 래퍼 SoftMatchPerceptionDistillSparseDetector(models/distill/soft_match.py)를 올린다.
#   두 이름(projects.mmdet3d_plugin / mmdet3d_plugin) 이중 등록을 피하는 규칙은 tools/perception_distill_register.py 와 같다.
import importlib
import sys

_base = "mmdet3d_plugin" if ("mmdet3d_plugin" in sys.modules and "projects.mmdet3d_plugin" not in sys.modules) \
    else "projects.mmdet3d_plugin"
importlib.import_module(_base + ".models.encoder.sensor_tokens")
importlib.import_module(_base + ".models.sensor_token_detector")
importlib.import_module(_base + ".models.distill.soft_match")
