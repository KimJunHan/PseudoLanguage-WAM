# 수정(2026-11-30): 사용자 지시 "nuScenes 개선 다른 방향(GPU2)" — 새 등록 모듈. 언어 앙상블 교사 지도 증류 config 의 custom_imports 가 부른다.
#   EnsembleMapDistillSparseDetector(models/distill/ensemble_map_distill.py)를 올린다. 이중 등록 회피 규칙은 tools/self_distill_register.py 와 같다.
import importlib
import sys

_base = "mmdet3d_plugin" if ("mmdet3d_plugin" in sys.modules and "projects.mmdet3d_plugin" not in sys.modules) \
    else "projects.mmdet3d_plugin"
importlib.import_module(_base + ".models.distill.ensemble_map_distill")
