# 수정(2026-11-17): 사용자 지시 "언어 토큰이 LiDAR와 Radar 3D 정보를 생성하게 해야 한다" — 변형 C 2단계(./train.py + use_camera, 변형 C 1단계 EMA 에서 시작).
_base_ = ["./train.py"]
model = dict(pseudo_sensor=dict(use_camera=True))
load_from = "./results/hipad_nusc_pseudo_sensor_c_e3_nuim_stage1/iter_175600_ema.pth"
run_name = "hipad_nusc_pseudo_sensor_c_e3_nuim_stage2"
