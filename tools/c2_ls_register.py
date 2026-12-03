# 수정(2026-12-03): C2-LS 등록 모듈 — map_gap 등록(검출 DN·map_gap)과 같은 규칙으로 c2_ls 를 올린다. 새 파일.
import importlib
import sys

import tools.map_gap_register  # noqa: F401  (DN·map_gap — s1_B 와 같은 등록)

_base = "mmdet3d_plugin" if ("mmdet3d_plugin" in sys.modules and "projects.mmdet3d_plugin" not in sys.modules) \
    else "projects.mmdet3d_plugin"
importlib.import_module(_base + ".models.decoder.c2_ls")
