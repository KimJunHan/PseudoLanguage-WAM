# 수정(2026-11-30): 사용자 승인 "설계+학습 기동 승인"(11-30) — 새 등록 모듈. configs/nuscenes/dn_final/lang_mapdiff/ 의 custom_imports 가 부른다.
#   DN(models/decoder/denoising) + 지도 정제기(models/decoder/map_diffusion) + 둘을 합친 SparseOneDecoderDNMapDiff 를 올린다.
#   공유 __init__.py 는 바꾸지 않는다(실행 중인 다른 작업이 import). 이중 등록 회피 규칙은 tools/det_dn_register.py 와 같다.
import importlib
import sys

_base = "mmdet3d_plugin" if ("mmdet3d_plugin" in sys.modules and "projects.mmdet3d_plugin" not in sys.modules) \
    else "projects.mmdet3d_plugin"
importlib.import_module(_base + ".models.decoder.denoising")
importlib.import_module(_base + ".models.decoder.map_diffusion")
importlib.import_module(_base + ".models.decoder.map_diffusion.decoder_dn_mapdiff")
