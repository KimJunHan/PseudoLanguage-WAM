# 수정(2026-11-30): 사용자 승인 "설계+학습 기동 승인"(11-30) — 새 파일. 대조 갈래 C(정제기 없음, 같은 길이·같은 lr 미세 조정).
#   설계·사전 등록 docs/nusc_dn_mapdiff_20261130.md §0·§1. ../../lang/stage1/train_ddp1.py(언어 + DN 1단계, 1 GPU × 16 × 누적 4)를 그대로 상속하고
#   시작 가중치(언어 + DN 1단계 최종 EMA)·일정(6 에폭)·lr(최고 4e-5, warmup 100 step)·이름만 바꾼다. 측정 전 고정.
_base_ = ["../../lang/stage1/train_ddp1.py"]
ft_epochs = 6
ft_iters = 1756 * ft_epochs                       # 10,536 micro-iter = optimizer step 2,634(누적 4), 표본 168,576 ≈ 6 에폭
load_from = "./results/hipad_nusc_dnfinal_lang_stage1_final_ema.pth"
optimizer = dict(lr=4e-5)                         # 1단계 최고 lr 4e-4 의 1/10 (img_backbone·img_neck lr_mult 0.5 는 상속)
lr_config = dict(policy="CosineAnnealing", warmup="linear", warmup_iters=100 * 4, warmup_ratio=1.0 / 3, min_lr_ratio=1e-3)
runner = dict(type="IterBasedRunner", max_iters=ft_iters)
checkpoint_config = dict(interval=1756, max_keep_ckpts=3)
evaluation = dict(interval=1756)
run_name = "hipad_nusc_dnfinal_lang_ftctl_stage1_ddp1"
