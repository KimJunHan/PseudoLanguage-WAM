# 수정(2026-11-23): 사용자 지시 "nuScenes 인지 향상" — 새 패키지. 레이더 교사 → 언어 학생 학습 전용 예측 증류 검출기.
#   models/__init__.py 를 고치지 않으려고 패키지 자동 import 밖에 둔다(tools/perception_distill_register.py 가 올린다).
from .perception_distill import PerceptionDistillSparseDetector
