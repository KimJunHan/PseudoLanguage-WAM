# 수정(2026-11-30): 사용자 지시 "nuScenes 개선 다른 방향(GPU2)" — 새 config. 관문(docs/nusc_gpu2_direction_20261130.md §0) 기준 갈래 B.
#   = 언어 + DN 2단계 1 GPU 판(../lang/stage2/train_ddp1.py: 언어 + DN 1단계 최종 EMA 에서 시작, 8 × 누적 6, G = 6, 35,160 iter 레시피)에서
#   학습 길이만 6,000 iter 로 줄인다. lr 은 분모를 본 학습 길이 35,160 으로 고정한 같은 코사인(11-24 짧은 시험과 같은 훅) → 매 iter lr 이
#   본 학습 처음 6,000 iter 와 같다. 그 밖(EMA·배치·fp16·체크포인트 간격·데이터)은 그대로.
_base_ = ["../lang/stage2/train_ddp1.py"]

cumulative_iters = 6
custom_imports = dict(imports=["tools.plan_diffusion_map_register", "tools.nusc_pilot_register"], allow_failed_imports=False)
lr_config = dict(_delete_=True, policy="FixedHorizonCosineAnnealing", horizon_iters=35160,
                 warmup="linear", warmup_iters=500 * cumulative_iters, warmup_ratio=1.0 / 3, min_lr_ratio=1e-3)
runner = dict(max_iters=6000)
run_name = "ensmap_gate_arm_base"
