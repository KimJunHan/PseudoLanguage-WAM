# WAM 학생(GRPO full_s0 EMA) 적재 시험: 에이전트 setup 과 같은 순서(config → plugin import → build_detector → load_checkpoint).
#   (sv 컨테이너, cwd = WAM 저장소) python /workspace/sv/rl/wam_cl/smoke_load.py
import importlib
import os
import sys
import time

R = "/workspace/sv/third_party/PseudoLanguage-WAM"
os.chdir(R)
sys.path.insert(0, R)
from mmcv import Config  # noqa: E402
from mmcv.runner import load_checkpoint  # noqa: E402
from mmdet.models import build_detector  # noqa: E402

CFG = f"{R}/configs/b2d/v2_teacher/stage2/test_e3_nuim.py"
CKPT = "/workspace/sv/laq_ckpts/local_pc/b2d/student_grpo_full_s0/final_ema.pth"
cfg = Config.fromfile(CFG)
cfg.model.head.onedecoder_head.with_close_loop = True
print("plugin_dir", cfg.plugin_dir)
importlib.import_module(".".join(os.path.dirname(cfg.plugin_dir).split("/")))
t0 = time.time()
model = build_detector(cfg.model, test_cfg=cfg.get("test_cfg"))
ck = load_checkpoint(model, CKPT, map_location="cpu")
model.cuda().eval()
n = sum(p.numel() for p in model.parameters())
print(f"OK params {n / 1e6:.1f}M load {1000 * (time.time() - t0):.0f} ms, qwen_cache_dir={getattr(model, 'qwen_cache_dir', None)}")
# 앵커 대조: kmeans 파일(로컬 /opt/HiP-AD 사본) 값이 체크포인트로 덮였는지 / 파일과 같은지
import numpy as np  # noqa: E402
import torch  # noqa: E402
sd = torch.load(CKPT, map_location="cpu")
sd = sd.get("state_dict", sd)
for k, v in model.state_dict().items():
    if "anchor" in k and v.dim() >= 2:
        print(f"{k:70s} {tuple(v.shape)} in_ckpt={k in sd}")
for f in sorted(os.listdir("/opt/HiP-AD/data/kmeans")):
    a = np.load(os.path.join("/opt/HiP-AD/data/kmeans", f))
    hits = [k for k, v in sd.items() if tuple(v.shape) == a.shape]
    same = [k for k in hits if np.allclose(sd[k].float().numpy(), a, atol=1e-5)]
    print(f"{f:32s} {a.shape} ckpt_same_shape={hits[:3]} equal={same[:3]}")
