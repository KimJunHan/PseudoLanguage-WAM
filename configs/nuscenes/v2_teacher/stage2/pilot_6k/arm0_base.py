# 수정(2026-11-24): 사용자 지시 "nuScenes 인지 짧은 2단계 시험" — 새 config. 갈래 (0) 증류 없음.
#   기준 = LaQ-AD 2단계 ../train_e3_nuim.py(언어 1단계 EMA iter_43900_ema 에서 시작, 1 GPU 8×6, G=6, fp16 정적 32 + neck bf16, EMA 0.9985/267).
#   바꾸는 것은 학습 길이뿐이다(설계 docs/nusc_perception_pilots_20261124.md §3):
#   (1) runner.max_iters 35,160 → 6,000.
#   (2) lr 일정: 같은 코사인(warmup linear 3,000 micro-iter·비율 1/3, min_lr_ratio 1e-3)을 분모만 본 학습 길이 35,160 으로 고정한
#       FixedHorizonCosineAnnealing(mmdet3d_plugin/apis/fixed_horizon_lr_hook.py) → 매 iter lr 이 본 학습 처음 6,000 iter 와 같다.
#       (mmcv 기본 CosineAnnealing 은 runner.max_iters 를 분모로 써서 6,000 으로 줄이면 감쇠가 5.86 배 빨라진다.)
#   EMA(감쇠·ramp·update_every)·체크포인트 간격(3,516)·배치·seed 는 본 학습과 같다 → 6,000 iter EMA = 본 학습 6,000 iter 시점 EMA 와 같은 정의.
_base_ = ["../train_e3_nuim.py"]

cumulative_iters = 6
custom_imports = dict(imports=["tools.plan_diffusion_map_register", "tools.nusc_pilot_register"], allow_failed_imports=False)
lr_config = dict(_delete_=True, policy="FixedHorizonCosineAnnealing", horizon_iters=35160,
                 warmup="linear", warmup_iters=500 * cumulative_iters, warmup_ratio=1.0 / 3, min_lr_ratio=1e-3)
runner = dict(max_iters=6000)
run_name = "pilot6k_nusc_s2_arm0_base"
