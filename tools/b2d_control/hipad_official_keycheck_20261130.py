# 수정(2026-11-30): 새 파일 — 공식 HiP-AD stage2 체크포인트(ckpts/hipad_stage2.pth)와 우리 리팩터 모델(config)의 키·형상 대조(CPU).
#   사용: CUDA_VISIBLE_DEVICES="" python tools/b2d_control/hipad_official_keycheck_20261130.py <config> <ckpt> [--out json]
import argparse, importlib, json, os, sys, hashlib
import torch
from mmcv import Config
from mmdet.models import build_detector

ap = argparse.ArgumentParser()
ap.add_argument("config"); ap.add_argument("ckpt"); ap.add_argument("--out", default=None)
a = ap.parse_args()
cfg = Config.fromfile(a.config)
if cfg.get("plugin"):
    importlib.import_module(".".join(os.path.dirname(cfg.plugin_dir).split("/")))
cfg.model.head.onedecoder_head.with_close_loop = True   # 에이전트와 같은 설정
model = build_detector(cfg.model, test_cfg=cfg.get("test_cfg"))
ck = torch.load(a.ckpt, map_location="cpu")
top = sorted(ck.keys()) if isinstance(ck, dict) else []
sd = ck.get("state_dict", ck)
sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
msd = model.state_dict()
missing = sorted(set(msd) - set(sd)); unexpected = sorted(set(sd) - set(msd))
shape_mm = [(k, list(sd[k].shape), list(msd[k].shape)) for k in sorted(set(sd) & set(msd)) if tuple(sd[k].shape) != tuple(msd[k].shape)]
dtypes = sorted({str(v.dtype) for v in sd.values()})
nonfinite = [k for k, v in sd.items() if v.is_floating_point() and not torch.isfinite(v).all()]
res = dict(ckpt=a.ckpt, config=a.config, top_keys=top, meta=({k: str(v)[:300] for k, v in ck.get("meta", {}).items()} if isinstance(ck.get("meta"), dict) else None),
           n_ckpt=len(sd), n_model=len(msd), missing=missing, unexpected=unexpected, shape_mismatch=shape_mm,
           ckpt_dtypes=dtypes, nonfinite=nonfinite, n_params_ckpt=int(sum(v.numel() for v in sd.values())))
# load_checkpoint(strict=False) 과 같은 경로로 실제 적재가 되는지
from mmcv.runner import load_checkpoint
load_checkpoint(model, a.ckpt, map_location="cpu", strict=False)
print(json.dumps({k: (v if not isinstance(v, list) or len(v) < 40 else v[:40] + [f"... ({len(v)})"]) for k, v in res.items()}, indent=1, ensure_ascii=False))
if a.out:
    json.dump(res, open(a.out, "w"), indent=1, ensure_ascii=False)
sys.exit(0 if not (missing or unexpected or shape_mm or nonfinite) else 2)
