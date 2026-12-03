# 수정(2026-12-03): 장면 경계 시간 상태 이월 수정 — test_e3_nuim.py 와 같고 추론 때 scene_token 이 바뀌면 det/map/ego/plan 시간
#   뱅크를 모두 비운다(detector.SparseDetector._maybe_reset_banks, NAVSIM 과 같은 규칙). 원인: 뱅크 get() 의 |dt|<=2 s 마스크는
#   det 인스턴스 이월(update)만 막고 temp_gnn 의 key/value(직전 프레임 det 600·ego 1·plan 16 특징)는 막지 않는다. 또 nuScenes val 은
#   같은 로그의 연속 장면 58/149 경계가 |dt|<=2 s 라 직전 장면 인스턴스가 그대로 이어진다. 검사: docs/nusc_scene_leak_check_20261203.md
_base_ = ["./test_e3_nuim.py"]
model = dict(reset_bank_on_scene_change=True)
