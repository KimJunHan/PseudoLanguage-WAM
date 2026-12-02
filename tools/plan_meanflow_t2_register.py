# 신규(2026-12-01): MeanFlow T2·운동학 손실(models/decoder/noise_t/plan_meanflow_t2.py) 등록 모듈 — configs/navsim/v2_teacher/meanflow_t2_20261201/*.py 만 부른다.
#   tools/plan_meanflow_register.py 와 같은 규칙(이미 올라온 플러그인 패키지 이름을 따른다).
import importlib
import sys

import tools.plan_meanflow_register  # noqa: F401  부모 모듈 먼저

_base = "mmdet3d_plugin" if ("mmdet3d_plugin" in sys.modules and "projects.mmdet3d_plugin" not in sys.modules) \
    else "projects.mmdet3d_plugin"
importlib.import_module(_base + ".models.decoder.noise_t.plan_meanflow_t2")
