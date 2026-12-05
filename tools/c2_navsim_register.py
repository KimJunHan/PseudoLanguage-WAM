# 수정(2026-12-05): NAVSIM 통합 C2 최종 등록(새 파일) — NAVSIM 데이터셋 등록 + 검출 DN + nuScenes C2-R+E 등록(무수정) + NAVSIM 하위 클래스.
import importlib
import sys

import tools.navsim_v2_teacher_register  # noqa: F401
import tools.det_dn_register  # noqa: F401
import tools.c2_re_register  # noqa: F401

_base = "mmdet3d_plugin" if ("mmdet3d_plugin" in sys.modules and "projects.mmdet3d_plugin" not in sys.modules) \
    else "projects.mmdet3d_plugin"
importlib.import_module(_base + ".models.decoder.c2_navsim.c2_navsim_decoder")
