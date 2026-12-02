# 신규(2026-12-01): GGS 디코더 결선(models/decoder/noise_t/ggs_decoder.py: SparseOneDecoderMeanFlowGGS·LoadTeacherDonorSlotsNavsim) 등록 모듈.
#   configs/navsim/v2_teacher/ggs_20261201/*.py 의 custom_imports 만 부른다(기존 config 는 부르지 않음 → 기존 동작 무관).
#   tools/ggs_teacher_register.py(머리·교사 기하 로더)와 같은 패키지 이름 규칙.
import importlib
import sys

_base = "mmdet3d_plugin" if ("mmdet3d_plugin" in sys.modules and "projects.mmdet3d_plugin" not in sys.modules) \
    else "projects.mmdet3d_plugin"
importlib.import_module(_base + ".models.decoder.noise_t.plan_meanflow")
importlib.import_module(_base + ".models.decoder.noise_t.ggs_teacher")
importlib.import_module(_base + ".models.decoder.noise_t.ggs_loading")
importlib.import_module(_base + ".models.decoder.noise_t.ggs_decoder")
