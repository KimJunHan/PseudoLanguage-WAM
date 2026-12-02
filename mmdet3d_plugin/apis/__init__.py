from .train import custom_train_model
from .mmdet_train import custom_train_detector

# from .test import custom_multi_gpu_test
from . import ema_sidecar_hook  # noqa: F401  # 수정(2026-10-30): EMASidecarHook 등록(custom_hooks 에서 type 으로 사용)
from . import grouped_optimizer_constructor  # noqa: F401  # 수정(2026-11-09): GroupedOptimizerConstructor 등록(config optimizer.constructor 로 사용)
from . import bn_momentum_compat_hook  # noqa: F401  # 수정(2026-11-09): BackboneBNMomentumCompatHook 등록(with_cp=False config 의 custom_hooks 에서 사용)
from . import freeze_params_hook  # noqa: F401  # 수정(2026-11-10): 사용자 결정 "인지 고정" — FreezeParamsHook 등록(custom_hooks 에서 type 으로 사용)
