# 수정(2026-11-17): 사용자 지시 "언어 토큰이 LiDAR와 Radar 3D 정보를 생성하게 해야 한다" — 가상 센서(pseudo-sensor) 패키지.
#   models/__init__.py 는 이 패키지를 import 하지 않는다(기존 파일 불변). config 의 custom_imports(tools.pseudo_sensor_register)로만 등록.
from .targets import (TARGET_CHANNELS, compute_bev_targets, BuildPseudoSensorBEVTargets,  # noqa: F401
                      LoadPseudoSensorBEVTargets)
from .generator import PseudoSensorBEVGenerator  # noqa: F401
from .token_attn import PseudoSensorTokenAttn  # noqa: F401
from .detector import PseudoSensorSparseDetector  # noqa: F401
from .metrics import PseudoSensorMetric  # noqa: F401
