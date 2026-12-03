# 수정(2026-12-03): 학습형 지도 사전 — 새 파일. 추가 등록 A 등록(tools.c2_final_v4h_A_register) + 학습형 지도 사전 디코더·교사 카메라 저장 단계.
import importlib
import sys

import tools.c2_final_v4h_A_register  # noqa: F401

_base = "mmdet3d_plugin" if ("mmdet3d_plugin" in sys.modules and "projects.mmdet3d_plugin" not in sys.modules) \
    else "projects.mmdet3d_plugin"
importlib.import_module(_base + ".models.encoder.vl_tokens_cache.teacher_cam")
importlib.import_module(_base + ".models.decoder.c2_r.lang_map_prior")
