# 신규(2026-12-03, 사용자 "C2 근거 — 교사 기하 → 카메라 Gaussian splat + 확산으로 미래 영상(특징) 예측·보정, 인지를 Temporal 하게 개선"):
#   C2-T 0 단계(F0 관문) 자료 — 고정된 1단계 관문 기준 모델(map_gap_gate s1_B, 525 장면 학습)의 FPN stride-16 특징을 train 분할 전체(학습 525 + 보류 175 장면)에서 덤프.
#   val 은 읽지 않는다(eval_split='train' 만 허용). 추론 경로(test 파이프라인·영상 증강·fp16/bf16 neck)는 평가와 같다. 교사 캐시는 이 단계에서 쓰지 않으므로 파이프라인에서 뺀다.
"""사용: CUDA_VISIBLE_DEVICES=<g> python tools/c2_temporal/dump_feats.py <split: fit|held> <out_dir> [--ckpt ..] [--max N]
출력: <out_dir>/<split>_feat.npy (N,6,256,16,44) float16 memmap, <split>_meta.npz(tokens, scene, timestamp, proj (N,6,4,4), T_global (N,4,4))."""
import argparse, functools, json, os, sys, time
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tools"))
import nusc_trainsub_eval as E  # noqa: E402

PKL = dict(fit=os.path.join(ROOT, "results/nusc_trainsub/stride4/nuscenes_infos_train_excl_s4.pkl"),   # 학습 525 장면
           held=os.path.join(ROOT, "results/nusc_trainsub/stride4/nuscenes_infos_train_s4.pkl"))       # 보류 175 장면(train 분할)
CFG = os.path.join(ROOT, "configs/nuscenes/dn_final/map_gap_gate/test_s1_B.py")
LEVEL = 2          # strides [4, 8, 16, 32] → 16
C, H, W = 256, 16, 44


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("split", choices=["fit", "held"]); ap.add_argument("out")
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "results/nusc_map_gap_gate_20261201/train_s1_B_s0/iter_7908.pth"))
    ap.add_argument("--max", type=int, default=0)
    a = ap.parse_args()
    E.check_gpu_rule()
    import torch
    from mmcv.parallel import MMDataParallel, scatter
    from mmcv.runner import load_checkpoint, wrap_fp16_model
    from mmdet.datasets import build_dataset
    from mmdet.datasets import build_dataloader as bdl
    from mmdet.models import build_detector
    os.makedirs(a.out, exist_ok=True)
    cfg_path = E.write_subset_cfg(a.out, CFG, PKL[a.split])
    os.replace(cfg_path, os.path.join(a.out, f"{a.split}_cfg.py")); cfg_path = os.path.join(a.out, f"{a.split}_cfg.py")
    cfg, base = E.setup_cfg(cfg_path, dict(cudnn_benchmark=False))
    assert cfg.data.test.get("eval_split") == "train" and "nuscenes_infos_train" in cfg.data.test.ann_file   # val 금지
    pipe = [p for p in cfg.data.test.pipeline if p["type"] != "LoadTeacherCacheNusc"]
    pipe[-1] = dict(type="Collect", keys=["img", "projection_mat", "image_wh"], meta_keys=["T_global", "timestamp", "scene_token", "token"])
    cfg.data.test.pipeline = pipe
    cfg.data.test.test_mode = True; cfg.data.test.pop("samples_per_gpu", None)
    cfg.model.pretrained = None; cfg.model.train_cfg = None
    ds = build_dataset(cfg.data.test)
    if a.max:
        ds.data_infos = ds.data_infos[:a.max]
    n = len(ds)
    loader = bdl(ds, samples_per_gpu=1, workers_per_gpu=8, dist=False, shuffle=False)
    model = build_detector(cfg.model, test_cfg=cfg.get("test_cfg"))
    if cfg.get("fp16", None) is not None:
        wrap_fp16_model(model)
    tl = torch.load; torch.load = functools.partial(tl, weights_only=False)
    try:
        load_checkpoint(model, a.ckpt, map_location="cpu")
    finally:
        torch.load = tl
    model = model.cuda().eval()
    model.use_deformable_func = False          # 덤프 전용: 특징을 (B, N, C, H, W) 그대로 받는다(값은 같음)
    feat = np.lib.format.open_memmap(os.path.join(a.out, f"{a.split}_feat.npy.tmp"), mode="w+", dtype=np.float16, shape=(n, 6, C, H, W))
    toks, scen, ts, proj, Tg = [], [], [], [], []
    t0 = time.time()
    with torch.no_grad():
        for i, data in enumerate(loader):
            d = scatter(data, [0])[0]
            img = d["img"]
            fm = model.extract_feat(img)
            f = fm[LEVEL][0]
            assert f.shape == (6, C, H, W), f.shape
            if not torch.isfinite(f).all():
                raise RuntimeError(f"비유한 특징 i={i}")
            feat[i] = f.float().cpu().numpy().astype(np.float16)
            m = d["img_metas"][0]
            toks.append(m["token"]); scen.append(m["scene_token"]); ts.append(float(m["timestamp"]))
            proj.append(d["projection_mat"][0].float().cpu().numpy()); Tg.append(np.asarray(m["T_global"], np.float64))
            if i % 500 == 0:
                print(f"[dump {a.split}] {i}/{n} {time.time() - t0:.0f}s", flush=True)
    feat.flush(); del feat
    os.replace(os.path.join(a.out, f"{a.split}_feat.npy.tmp"), os.path.join(a.out, f"{a.split}_feat.npy"))
    np.savez(os.path.join(a.out, f"{a.split}_meta.npz"), tokens=np.array(toks), scene=np.array(scen), timestamp=np.array(ts),
             proj=np.stack(proj), T_global=np.stack(Tg), ckpt=os.path.realpath(a.ckpt), smoke=bool(a.max))
    json.dump(dict(split=a.split, n=n, ckpt=os.path.realpath(a.ckpt), level_stride=16, seconds=round(time.time() - t0, 1),
                   gpu=os.environ.get("CUDA_VISIBLE_DEVICES"), smoke=bool(a.max)), open(os.path.join(a.out, f"{a.split}_dump.json"), "w"), indent=1)
    print(f"[완료] {a.split} {n} 표본 {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
