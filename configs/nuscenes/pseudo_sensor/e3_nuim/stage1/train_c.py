# 수정(2026-11-17): 사용자 지시 "언어 토큰이 LiDAR와 Radar 3D 정보를 생성하게 해야 한다" — 변형 C(생성기가 언어 + 카메라를 읽는다).
#   ./train.py(변형 B)와 다른 것은 생성기 use_camera=True 하나(카메라 FPN stride 32 토큰 6×8×22 를 생성기 K/V 에 더함)와 run_name.
#   변형 B 가 주장(언어만으로 3D 생성), C 는 상한 참고.
_base_ = ["./train.py"]
model = dict(pseudo_sensor=dict(use_camera=True))
run_name = "hipad_nusc_pseudo_sensor_c_e3_nuim_stage1"
