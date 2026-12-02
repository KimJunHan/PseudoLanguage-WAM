# 신규(2026-11-30): 사용자 요청 "mean flow diffusion 개념 도입" — MeanFlow 계획 후보 머리(models/decoder/noise_t/plan_meanflow.py) 등록 모듈.
#   configs/navsim/v2_teacher/meanflow_20261130/*.py 의 custom_imports 만 부른다(기존 config 는 부르지 않음 → 기존 동작 무관).
#   tools/plan_diffusion_map_register.py 와 같은 규칙으로 이미 올라온 플러그인 패키지 이름을 따른다(두 이름 모두 등록하면 레지스트리 KeyError).
import importlib
import sys

_base = "mmdet3d_plugin" if ("mmdet3d_plugin" in sys.modules and "projects.mmdet3d_plugin" not in sys.modules) \
    else "projects.mmdet3d_plugin"
importlib.import_module(_base + ".models.decoder.temporal_bank.plan_map_memory_bank")
importlib.import_module(_base + ".models.decoder.noise_t.plan_diffusion_map")
importlib.import_module(_base + ".models.decoder.noise_t.plan_meanflow")
