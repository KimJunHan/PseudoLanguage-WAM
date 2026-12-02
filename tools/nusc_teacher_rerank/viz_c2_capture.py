# 신규(2026-12-02): 사용자 요청 "C2 3단 조감도(앵커 → 지도 정렬 잡음 → 복원 후보·선택)" 용 기록(시각화 전용, 지표·선택·조정 없음).
#   배포 nuScenes 학생(s0, splat 재채점 설정 = dump_full.py 와 같은 cfg_options)으로 val 의 연속 구간을 평가와 같은 경로(배치 1, 순서대로,
#   HIPAD_DAF_DETERMINISTIC=1, cudnn_benchmark=False)로 추론하면서 MapAlignedPlanTruncatedDiffusion.forward 의 입력 앵커·지도 기억·출력 x_t 와
#   _aniso_eps 의 z·eps 를 기록한다. 추론 잡음은 모듈 자체의 고정 시드(infer_seed, infer_seed+1) 그대로이며 새 시드를 정하지 않는다.
#   단언(어긋나면 멈춤): 구간의 모든 표본에서 plan_temp_2hz·plan_modes 가 배포 results.pkl 과 1e-4 안 일치.
#   기존 소스 무수정(forward·_aniso_eps 감싸기만).
#   사용: CUDA_VISIBLE_DEVICES=3 HIPAD_DAF_DETERMINISTIC=1 PYTHONPATH=. python tools/nusc_teacher_rerank/viz_c2_capture.py --start S --target I --out X.npz
import argparse
import copy
import functools
import os
import pickle
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from tools.select_splat_rescore import _setup  # noqa: E402

SEED_DIR = "results/eval_prevfinal_m0_ema_det_sel"
CFG = "configs/nuscenes/v2_teacher/stage2/test_e3_nuim.py"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, required=True); ap.add_argument("--target", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES", "") in ("", "1", "2") or os.environ.get("HIPAD_DAF_DETERMINISTIC") != "1":
        raise SystemExit("GPU0/3 하나만, HIPAD_DAF_DETERMINISTIC=1")
    import torch
    torch.backends.cudnn.benchmark = False
    from mmcv.parallel import MMDataParallel
    from mmcv.runner import load_checkpoint, wrap_fp16_model
    from mmdet.apis import set_random_seed
    from mmdet.datasets import build_dataloader, build_dataset
    from mmdet.models import build_detector
    from torch.utils.data import Subset

    sel = os.path.join(SEED_DIR, "splat_rescore_trainsel")
    ckpt = open(os.path.join(sel, "checkpoint.txt")).read().strip()
    opts = {}
    for kv in open(os.path.join(sel, "cfg_options.txt")).read().split():
        k, v = kv.split("=", 1); opts[k] = v if v in ("splat", "box") else float(v)
    opts["cudnn_benchmark"] = False
    cfg = _setup(CFG, opts); cfg.model.pretrained = None; cfg.model.train_cfg = None
    dcfg = copy.deepcopy(cfg.data.test); dcfg.test_mode = True; dcfg.pop("samples_per_gpu", None)
    assert os.path.basename(dcfg.ann_file).endswith("_val.pkl")
    ds = build_dataset(dcfg); infos = ds.data_infos
    set_random_seed(0, deterministic=False)
    model = build_detector(cfg.model, test_cfg=cfg.get("test_cfg"))
    if cfg.get("fp16", None) is not None:
        wrap_fp16_model(model)
    tl = torch.load; torch.load = functools.partial(tl, weights_only=False)
    try:
        load_checkpoint(model, ckpt, map_location="cpu")
    finally:
        torch.load = tl
    model = MMDataParallel(model, device_ids=[0]).eval()
    dec = None
    for n, m in model.module.named_modules():
        if hasattr(m, "plan_diffusion") and m.plan_diffusion is not None:
            dec = m
    diff = dec.plan_diffusion
    print("diffusion", type(diff).__name__, "infer_t", diff.infer_t, "seed", diff.infer_seed, "selective", diff.selective,
          "noise_mode", diff.noise_mode, "clip", diff.clip_to_boundary, flush=True)
    cap = {}
    f0, e0 = diff.forward, diff._aniso_eps

    def fwd(anchor, map_memory=None):
        x_t, te = f0(anchor, map_memory=map_memory)
        cap["anchor"] = anchor.detach().float().cpu().numpy().copy(); cap["x_t"] = x_t.detach().float().cpu().numpy().copy()
        cap["mem"] = None if map_memory is None else {k: v.detach().float().cpu().numpy().copy() for k, v in map_memory.items() if torch.is_tensor(v)}
        return x_t, te

    def aeps(z, mean_m, map_memory, r=None):
        eps = e0(z, mean_m, map_memory, r)
        cap["z"] = z.detach().float().cpu().numpy().copy(); cap["eps"] = eps.detach().float().cpu().numpy().copy()
        cap["mean_m"] = mean_m.detach().float().cpu().numpy().copy()
        return eps
    diff.forward, diff._aniso_eps = fwd, aeps

    _tl = torch.load; torch.load = functools.partial(_tl, map_location="cpu", weights_only=False)
    try:
        res = pickle.load(open(os.path.join(SEED_DIR, "results.pkl"), "rb"))
    finally:
        torch.load = _tl
    idx = list(range(a.start, a.target + 1))
    loader = build_dataloader(Subset(ds, idx), samples_per_gpu=1, workers_per_gpu=2, dist=False, shuffle=False)
    md = 0.0; out = None
    for j, data in enumerate(loader):
        i = idx[j]; cap.clear()
        with torch.no_grad():
            r = model(return_loss=False, rescale=True, **data)[0]
        r = r.get("img_bbox", r); rr = res[i].get("img_bbox", res[i])
        d = max(float(np.abs(np.asarray(r[k], np.float32) - np.asarray(rr[k], np.float32)).max()) for k in ("plan_temp_2hz", "plan_modes"))
        md = max(md, d)
        print(f"[{i}] scene {infos[i]['scene_token'][:8]} maxdiff {d:.2e} mem {'none' if cap.get('mem') is None else 'yes'}", flush=True)
        # 수정(2026-12-02): nuScenes 설정은 장면 경계에서 뱅크를 초기화하지 않아(dump_full.py 19:14 기록) 구간 앞쪽 장면은 전수 실행과 다를 수 있다
        #   → 앞 장면은 차이를 기록만 하고, 대상 장면(대상 색인과 같은 scene_token)의 모든 프레임에서 1e-4 일치를 단언한다.
        if infos[i]["scene_token"] != infos[a.target]["scene_token"] and not os.environ.get("VIZ_STRICT"):
            md = 0.0
        elif md > 1e-4:
            raise RuntimeError(f"색인 {i}: 배포 results.pkl 과 다름 {md}")
        if i == a.target:
            info = infos[i]
            out = dict(idx=i, token=info["token"], scene=info["scene_token"], anchor=cap["anchor"][0], x_t=cap["x_t"][0],
                       z=cap.get("z", np.zeros(0))[0] if "z" in cap else np.zeros(0), eps=cap["eps"][0] if "eps" in cap else np.zeros(0),
                       mean_m=cap["mean_m"][0] if "mean_m" in cap else np.zeros(0),
                       cmd=int(np.asarray(info["gt_ego_fut_cmd"]).argmax()),
                       gt=np.asarray(info["gt_ego_fut_trajs"], np.float32).cumsum(0)[:6, :2], gt_mask=np.asarray(info["gt_ego_fut_masks"], np.float32),
                       infer_t=diff.infer_t, infer_seed=diff.infer_seed, maxdiff=md)
            if cap.get("mem") is not None:
                for k, v in cap["mem"].items():
                    out["mem_" + k] = v[0]
    np.savez(a.out, **out)
    print("[완료]", a.out, "maxdiff", md, flush=True)


if __name__ == "__main__":
    main()
