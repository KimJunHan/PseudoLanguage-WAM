# 수정(2026-11-26): 사용자 지시 "지도 — 언어 기반 확산 정제" — 새 패키지. models/decoder/__init__.py 에는 넣지 않는다
#   (실행 중인 다른 작업이 import 하는 공유 파일을 바꾸지 않으려고). config 의 custom_imports = tools.map_diffusion_register 로 올린다.
from .refiner import MapLangDiffusionRefiner
from .decoder_mapdiff import SparseOneDecoderMapDiff
