# 수정(2026-12-03): 장면 경계 초기화 규약(사용자 16:4x 승인, 최종 평가 규약 통일) — test_e3_nuim.py 와 같고 추론 때 scene_token(= 경로 folder)이
#   바뀌면 det/map/ego/plan 시간 뱅크를 모두 비운다(detector.SparseDetector._maybe_reset_banks). 근거: docs/nusc_scene_leak_check_20261203.md
_base_ = ["./test_e3_nuim.py"]
model = dict(reset_bank_on_scene_change=True)
