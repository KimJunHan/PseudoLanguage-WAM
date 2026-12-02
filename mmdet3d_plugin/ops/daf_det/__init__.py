# 수정(2026-11-11): 평가 전용 결정적 순전파 확장(deformable_aggregation_det_ext)을 담는 별도 패키지.
#   원본 deformable_aggregation_ext(.so)와 이름·파일이 모두 다르므로 기존 확장과 그것을 읽은 실행 중 작업에 영향이 없다.
#   이 패키지는 HIPAD_DAF_DETERMINISTIC=1 일 때만 ops/deformable_aggregation.py 가 지연 import 한다.
#   빌드: cd mmdet3d_plugin/ops/daf_det && MAX_JOBS=4 python setup.py build_ext --inplace
