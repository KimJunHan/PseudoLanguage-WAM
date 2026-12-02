# 수정(2026-11-17): 사용자 지시 "언어 토큰이 LiDAR와 Radar 3D 정보를 생성하게 해야 한다" — GPU 스모크(≤3 분, 학습 아님).
#   실제 train 표본 batch 개(학습과 같은 batch 16·같은 파이프라인·증강, 스트림 그룹 0)를 한 번 읽어 고정하고, 같은 배치로
#   학습 모드 forward_train + 역전파 + AdamW step 을 --iters 번 돌린다(fp16 은 학습과 같이 wrap_fp16_model + 정적 배율 32).
#   확인: 손실 유한, 생성기 출력·합성 K/V 형상, 생성기·언어 사영·게이트 기울기, 최대 GPU 메모리, iter 시간.
#   비교를 위해 같은 스크립트로 LaQ-AD 최종 1단계 config(가상 센서 없음)도 돌릴 수 있다(--config 로 지정, 정답 읽기 단계 없음).
#   사용: CUDA_VISIBLE_DEVICES=3 PYTHONPATH=. python tools/pseudo_sensor/smoke_gpu.py --config <cfg> --target-root <정답 폴더>
import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.getcwd())
_orig_load = torch.load


def _load(*a, **kw):
    kw.setdefault("weights_only", False)
    return _orig_load(*a, **kw)


torch.load = _load

import projects.mmdet3d_plugin  # noqa: F401,E402
from mmcv import Config  # noqa: E402
from mmcv.parallel import collate, scatter  # noqa: E402
from mmcv.runner import wrap_fp16_model  # noqa: E402
from mmcv.utils import import_modules_from_strings  # noqa: E402
from mmdet.datasets import build_dataset  # noqa: E402
from mmdet.models import build_detector  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--target-root", default=None)
    ap.add_argument("--iters", type=int, default=4)
    ap.add_argument("--batch", type=int, default=0, help="0 = config 의 samples_per_gpu")
    a = ap.parse_args()
    t_start = time.time()
    cfg = Config.fromfile(a.config)
    if cfg.get("custom_imports"):
        import_modules_from_strings(**cfg.custom_imports)
    pipe = [dict(p) for p in cfg.data.train.pipeline]
    for p in pipe:
        if p["type"] == "LoadPseudoSensorBEVTargets" and a.target_root:
            p["root"] = a.target_root
    cfg.data.train.pipeline = pipe
    ds = build_dataset(cfg.data.train)
    B = a.batch or cfg.data.samples_per_gpu
    G = int(cfg.data.get("num_stream_groups", 1))
    samples = []
    for i in range(B):
        idx = dict(idx=i, aug_config=ds.get_augmentation())
        if G > 1:
            idx["stream_group"] = 0
        samples.append(ds[idx])
    batch = collate(samples, samples_per_gpu=B)
    t_data = time.time() - t_start
    cfg.model.train_cfg = None
    model = build_detector(cfg.model)
    model.init_weights()
    model = model.cuda().train()
    if cfg.get("fp16"):
        wrap_fp16_model(model)
    scale = float(cfg.fp16.loss_scale) if cfg.get("fp16") else 1.0
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5, weight_decay=1e-3)
    data = scatter(batch, [torch.cuda.current_device()])[0]
    print(f"[smoke] config {a.config}, batch {B}, 스트림 그룹 {G}, 자료 준비 {t_data:.1f} s", flush=True)
    torch.cuda.reset_peak_memory_stats()
    ps = getattr(model, "pseudo_sensor", None)
    for it in range(a.iters):
        torch.cuda.synchronize(); t0 = time.time()
        opt.zero_grad(set_to_none=True)
        d = {k: v for k, v in data.items()}
        img = d.pop("img")
        losses = model.forward_train(img, **d)
        tot = sum(v for k, v in losses.items() if "loss" in k)
        (tot * scale).backward()
        for p in model.parameters():
            if p.grad is not None:
                p.grad.div_(scale)
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 25)
        opt.step()
        torch.cuda.synchronize(); dt = time.time() - t0
        bad = [k for k, v in losses.items() if not torch.isfinite(v).all()]
        ps_l = {k: round(float(v), 4) for k, v in losses.items() if k.startswith("pseudo")}
        print(f"[smoke] iter {it}: {dt:.2f} s, 총 손실 {float(tot):.3f}, grad_norm {float(gn):.2f}, 비유한 {bad}, 가상 센서 {ps_l}",
              flush=True)
        if bad:
            raise SystemExit(f"비유한 손실 {bad}")
        if it == 0 and ps is not None:
            g = lambda m: sum(float(p.grad.abs().sum()) for p in m.parameters() if p.grad is not None)  # noqa: E731
            attn = model.head.onedecoder_head.qwen_token_attn
            print(f"[smoke] 기울기 합 |∇|: 생성기 {g(ps):.3e}, 언어 사영 {g(attn.qwen_token_proj):.3e}, "
                  f"게이트 {float(attn.gate.grad.abs().sum()) if attn.gate.grad is not None else 0:.3e}", flush=True)
            with torch.no_grad():
                d2 = {k: v for k, v in data.items()}
                d2 = model._maybe_load_qwen_cache(d2)
                L = d2["qwen_hidden"].shape[1]
                d2, out = model._pseudo_sensor(d2, model.extract_feat(d2.pop("img")) if ps.use_camera else None)
            print(f"[smoke] 언어 {L} 토큰 → 합성 K/V {tuple(d2['qwen_hidden'].shape)} {d2['qwen_hidden'].dtype}, "
                  f"유형 {sorted(set(d2['qwen_type'].unique().tolist()))}, lidar {tuple(out['lidar'].shape)}, "
                  f"radar {tuple(out['radar'].shape)}", flush=True)
    print(f"[smoke] 최대 GPU 메모리 할당 {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB, "
          f"예약 {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB, 전체 {time.time() - t_start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
