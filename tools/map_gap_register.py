# 수정(2026-12-01): 사용자 결정 "지도 개선 후보 R1 + C1 진행" — 새 등록 모듈. configs/nuscenes/dn_final/map_gap_gate/ 의 custom_imports 가 부른다.
#   검출 DN(tools.det_dn_register)과 map_gap 모듈(R1 GeoDetMapAttention, C1 GeoQwenTokenAttn·SparseOneDecoderDNGeo·교사 대조 로더)을 올린다.
#   두 이름(projects.mmdet3d_plugin / mmdet3d_plugin) 이중 등록을 피하는 규칙은 tools/det_dn_register.py 와 같다.
import importlib
import sys

_base = "mmdet3d_plugin" if ("mmdet3d_plugin" in sys.modules and "projects.mmdet3d_plugin" not in sys.modules) \
    else "projects.mmdet3d_plugin"
importlib.import_module(_base + ".models.decoder.denoising")
importlib.import_module(_base + ".models.decoder.map_gap")
