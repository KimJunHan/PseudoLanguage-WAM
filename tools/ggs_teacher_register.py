# 신규(2026-12-01): GGS 교사 Gaussian 특징 장(models/decoder/noise_t/ggs_teacher.py)·교사 기하 로더(ggs_loading.py) 등록 모듈.
#   GGS config 의 custom_imports 만 부른다(기존 config 는 부르지 않음 → 기존 동작 무관). tools/plan_meanflow_register.py 와 같은 패키지 이름 규칙.
import importlib
import sys

_base = "mmdet3d_plugin" if ("mmdet3d_plugin" in sys.modules and "projects.mmdet3d_plugin" not in sys.modules) \
    else "projects.mmdet3d_plugin"
importlib.import_module(_base + ".models.decoder.noise_t.plan_meanflow")
importlib.import_module(_base + ".models.decoder.noise_t.ggs_teacher")
importlib.import_module(_base + ".models.decoder.noise_t.ggs_loading")
