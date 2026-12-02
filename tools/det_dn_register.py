# 수정(2026-11-26): 사용자 지시 "DN 관문" — 새 등록 모듈. configs/nuscenes/v2_teacher/stage1/dn_gate/ 의 custom_imports 가 부른다.
#   검출 DN(SparseOneDecoderDN·SparseBox3DTargetDN·DNInstanceBank, models/decoder/denoising/)을 올린다.
#   두 이름(projects.mmdet3d_plugin / mmdet3d_plugin) 이중 등록을 피하는 규칙은 tools/perception_distill_register.py 와 같다.
import importlib
import sys

_base = "mmdet3d_plugin" if ("mmdet3d_plugin" in sys.modules and "projects.mmdet3d_plugin" not in sys.modules) \
    else "projects.mmdet3d_plugin"
importlib.import_module(_base + ".models.decoder.denoising")
