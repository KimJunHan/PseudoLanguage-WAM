# 수정(2026-11-24): 사용자 지시 "nuScenes 인지 짧은 2단계 시험" — 새 config. 갈래 (3) 언어 1단계 EMA 교사 자기 증류.
#   기준 = ../self_distill/train_e3_nuim_selfdistill.py. 바꾸는 것은 학습 길이뿐(./arm0_base.py 와 같은 두 줄).
_base_ = ["../self_distill/train_e3_nuim_selfdistill.py"]

cumulative_iters = 6
custom_imports = dict(imports=["tools.self_distill_register", "tools.plan_diffusion_map_register",
                               "tools.nusc_pilot_register"], allow_failed_imports=False)
lr_config = dict(_delete_=True, policy="FixedHorizonCosineAnnealing", horizon_iters=35160,
                 warmup="linear", warmup_iters=500 * cumulative_iters, warmup_ratio=1.0 / 3, min_lr_ratio=1e-3)
runner = dict(max_iters=6000)
run_name = "pilot6k_nusc_s2_arm3_selfdistill"
