# 수정(2026-11-17): 사용자 지시 "언어 토큰이 LiDAR와 Radar 3D 정보를 생성하게 해야 한다" — 변형 C MCMC SFT(./sft_mcmc.py + use_camera, 변형 C 2단계 EMA·정답).
_base_ = ["./sft_mcmc.py"]
model = dict(pseudo_sensor=dict(use_camera=True))
data = dict(train=dict(plan_sft_target_file="results/mcmc_sft/pseudo_sensor_c_e3_nuim_v23/targets_mcmc.npz"))
load_from = "./results/hipad_nusc_pseudo_sensor_c_e3_nuim_stage2/iter_35160_ema.pth"
run_name = "hipad_nusc_pseudo_sensor_c_e3_nuim_stage3_sft_mcmc"
