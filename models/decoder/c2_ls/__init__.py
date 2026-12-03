# 수정(2026-12-03): C2-LS 새 패키지(장거리·정지 물체 + 지도 배치 교사 Gaussian 사전). models/decoder/__init__.py 에는 넣지 않는다
#   (실행 중인 다른 작업이 import 하는 공유 파일 무수정). config custom_imports = tools.c2_ls_register.
from .teacher_prior import SparseOneDecoderDNTeacherPrior
