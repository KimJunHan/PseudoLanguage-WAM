# 수정(2026-12-03): C2-R 등록 모듈 — s1_B 와 같은 등록(map_gap) + c2_r. 새 파일.
import importlib
import sys

import tools.map_gap_register  # noqa: F401

_base = "mmdet3d_plugin" if ("mmdet3d_plugin" in sys.modules and "projects.mmdet3d_plugin" not in sys.modules) \
    else "projects.mmdet3d_plugin"
importlib.import_module(_base + ".models.decoder.c2_r")
