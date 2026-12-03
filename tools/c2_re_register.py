# 수정(2026-12-03): C2-R+E(EntON) 등록 — C2-RP 등록(2 단계 기준 등록 + c2_r + c2rp) + c2re_decoder. 새 파일.
import importlib
import sys

import tools.c2_rp_register  # noqa: F401

_base = "mmdet3d_plugin" if ("mmdet3d_plugin" in sys.modules and "projects.mmdet3d_plugin" not in sys.modules) \
    else "projects.mmdet3d_plugin"
importlib.import_module(_base + ".models.decoder.c2_r.c2re_decoder")
importlib.import_module(_base + ".models.decoder.c2_r.c3e_diffusion")
