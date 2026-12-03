# 수정(2026-12-03): C2-RP(C2-R 계획 확장) 등록 — 2 단계 기준(arm_base)과 같은 등록 + c2_r 패키지 + c2rp_decoder. 새 파일.
import importlib
import sys

import tools.plan_diffusion_map_register  # noqa: F401
import tools.nusc_pilot_register  # noqa: F401
import tools.c2_r_register  # noqa: F401

_base = "mmdet3d_plugin" if ("mmdet3d_plugin" in sys.modules and "projects.mmdet3d_plugin" not in sys.modules) \
    else "projects.mmdet3d_plugin"
importlib.import_module(_base + ".models.decoder.c2_r.c2rp_decoder")
