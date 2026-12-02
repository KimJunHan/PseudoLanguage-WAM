# 수정(2026-11-26): 사용자 지시 "지도 — 언어 기반 확산 정제 관문" — 새 등록 모듈. configs/nuscenes/v2_teacher/stage1/map_diff_gate/ 의 custom_imports 가 부른다.
#   이중 등록 회피 규칙은 tools/det_dn_register.py 와 같다.
import importlib
import sys

_base = "mmdet3d_plugin" if ("mmdet3d_plugin" in sys.modules and "projects.mmdet3d_plugin" not in sys.modules) \
    else "projects.mmdet3d_plugin"
importlib.import_module(_base + ".models.decoder.map_diffusion")
