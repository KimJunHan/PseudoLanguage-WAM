# 수정(2026-11-24): 사용자 지시 "언어 1단계 EMA 교사 자기 증류" — 새 등록 모듈. 자기 증류 config 의 custom_imports 가 부른다.
#   학생 래퍼 LanguageSelfDistillSparseDetector(models/distill/self_distill.py, 부모 PerceptionDistillSparseDetector 도 함께 등록됨)를 올린다.
#   교사는 일반 언어 모델(SparseDetector)이라 센서 토큰 모듈은 올리지 않는다.
#   두 이름(projects.mmdet3d_plugin / mmdet3d_plugin) 이중 등록을 피하는 규칙은 tools/perception_distill_register.py 와 같다.
import importlib
import sys

_base = "mmdet3d_plugin" if ("mmdet3d_plugin" in sys.modules and "projects.mmdet3d_plugin" not in sys.modules) \
    else "projects.mmdet3d_plugin"
importlib.import_module(_base + ".models.distill.self_distill")
