# 수정(2026-11-09): VRAM→속도 전환(docs/vram_speed_nocp_20261109.md) — 영상 백본 활성 체크포인팅(with_cp)을 끌 때 BN 이동 통계 수식을 종전과 같게 유지.
#   이유: mmdet ResNet Bottleneck 은 with_cp=True 면 torch.utils.checkpoint 로 감싸므로, 역전파 재계산 forward 가 train 모드 BN 을 한 번 더 지나
#   블록(layer1~4, downsample 포함) BN 의 running_mean/var 를 micro-iter 당 2 회 갱신한다(stem bn1 은 체크포인트 밖이라 1 회;
#   재진입·비재진입 방식 모두 같음). 같은 배치 통계로 momentum m 갱신 2 회 = momentum 1-(1-m)^2 갱신 1 회(m=0.1 → 0.19)와 수식이 같다.
#   with_cp=False 에서는 img_backbone.layer* 안의 BN momentum 만 1-(1-m)^2 로 두어 종전 런·체크포인트와 같은 이동 통계(평가 동작)를 얻는다.
#   (CPU 확인: 기울기 차 0, running_mean/var 차 ≤ 2.4e-7.) num_batches_tracked 증가량(1 vs 2)은 momentum 이 있으면 쓰이지 않는다.
#   momentum 은 state_dict 에 없으므로 재개·평가 config 와 무관하다(before_run 마다 다시 설정). 기울기·손실에는 영향 없음.
from mmcv.parallel import is_module_wrapper
from mmcv.runner import HOOKS, Hook
from torch.nn.modules.batchnorm import _BatchNorm


@HOOKS.register_module(force=True)   # 수정(2026-11-09): 검토 — results/diag_navsim_s1_div_20261109/tools/diag_bn_compat.py 가 같은 이름을 먼저 등록(배치 32 검증 config 의 custom_imports) → 재등록 KeyError 방지, 두 구현 동작 같음
class BackboneBNMomentumCompatHook(Hook):
    def __init__(self, base_momentum=0.1, prefix="layer"):
        self.base = float(base_momentum)
        self.m2 = 1.0 - (1.0 - self.base) ** 2
        self.prefix = prefix

    def before_run(self, runner):
        m = runner.model.module if is_module_wrapper(runner.model) else runner.model
        bb = m.img_backbone
        assert not getattr(bb, "with_cp", False), "BackboneBNMomentumCompatHook 은 img_backbone.with_cp=False 전용(켜져 있으면 3~4 회 갱신이 된다)"
        n = 0
        for name, mod in bb.named_modules():
            if isinstance(mod, _BatchNorm):
                assert mod.momentum == self.base, f"{name}.momentum={mod.momentum} != {self.base}"
                if name.startswith(self.prefix):
                    mod.momentum = self.m2
                    n += 1
        assert n > 0, f"img_backbone.{self.prefix}* 에 BN 이 없다"
        runner.logger.info(f"[BackboneBNMomentumCompatHook] img_backbone.{self.prefix}* BN {n} 개 momentum {self.base} → {self.m2:.4f}")
