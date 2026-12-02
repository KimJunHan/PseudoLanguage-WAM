# 수정(2026-11-24): 사용자 지시 "nuScenes 인지 짧은 2단계 시험(6,000 iter)" — 새 파일.
#   짧은 시험의 lr 이 본 학습(35,160 iter) 처음 6,000 iter 와 같은 값이 되도록, 코사인 감쇠의 분모를 runner.max_iters 대신
#   고정 길이(horizon_iters)로 둔 lr 훅. 나머지(선형 워밍업 3,000 micro-iter·비율 1/3, min_lr_ratio 1e-3, iter 기준)는
#   mmcv CosineAnnealingLrUpdaterHook 그대로다(워밍업 계산은 부모 LrUpdaterHook 이 runner.iter 만으로 하므로 max_iters 와 무관).
#   mmcv 1.7.1 CosineAnnealingLrUpdaterHook.get_lr: annealing_cos(base_lr, base_lr × min_lr_ratio, runner.iter / runner.max_iters)
#   → 여기서는 runner.iter / horizon_iters. horizon_iters = max_iters 이면 부모와 비트 단위로 같다.
#   등록: tools/nusc_pilot_register.py (패키지 자동 import 밖 — apis/__init__.py 를 고치지 않음).
#   config 사용: lr_config = dict(policy="FixedHorizonCosineAnnealing", horizon_iters=35160, warmup=..., min_lr_ratio=...)
from mmcv.runner import HOOKS
from mmcv.runner.hooks.lr_updater import CosineAnnealingLrUpdaterHook, annealing_cos


@HOOKS.register_module()
class FixedHorizonCosineAnnealingLrUpdaterHook(CosineAnnealingLrUpdaterHook):
    def __init__(self, horizon_iters, **kwargs):
        self.horizon_iters = int(horizon_iters)
        if self.horizon_iters <= 0:
            raise ValueError(f"horizon_iters 는 양수여야 한다(받은 값 {horizon_iters})")
        super().__init__(**kwargs)
        if self.by_epoch:
            raise ValueError("FixedHorizonCosineAnnealing 은 iter 기준(by_epoch=False)만 지원한다")

    def before_run(self, runner):
        # 짧은 시험은 고정 길이 안쪽에서 끝나야 한다(넘으면 코사인 진행률이 1 을 넘어 lr 이 다시 오른다).
        if runner.max_iters > self.horizon_iters:
            raise ValueError(f"runner.max_iters {runner.max_iters} > horizon_iters {self.horizon_iters}")
        super().before_run(runner)

    def get_lr(self, runner, base_lr):
        if self.min_lr_ratio is not None:
            target_lr = base_lr * self.min_lr_ratio
        else:
            target_lr = self.min_lr
        return annealing_cos(base_lr, target_lr, runner.iter / self.horizon_iters)
