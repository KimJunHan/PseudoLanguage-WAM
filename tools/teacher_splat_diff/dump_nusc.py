# 신규(2026-12-02): Teacher-Splatted Selective Diffusion L1 선별(train 부분집합) — nuScenes 배포 학생(시드별 MCMC SFT EMA + 배포 splat 재채점)을
#   평가와 같은 경로(비분산·배치 1·순서대로·결정적 커널·cudnn_benchmark False)로 추론하되, 계획 확산 모듈만 군별 잡음으로 바꾼다.
#   군: O = 현행(학생 지도 잡음, 부모 forward 그대로) / T = 교사 장(방향·선택 + 점유 반사) / S = 장면 Sattolo 섞은 교사 장 /
#       Td = 교사 방향·선택만(반사 없음, 진단) / Tr = 반사만(방향은 등방, 진단).
#   기존 소스 무수정: 모듈 인스턴스를 TeacherSplattedPlanDiffusion.convert 로 바꾸고(매개변수 그대로) select 를 감싸 기록만 한다.
#   단언(어긋나면 멈춤): O 군의 부분집합 첫 장면(train 색인 0 부터 — 전수 기록과 이력 동일) cls·reg 가 전수 기록 dump_s{s}_train 과 1e-4 안 일치.
#   산출 <out>/dump.pt: samples(idx, token, scene, cmd, cls, reg(16,6,2), plan, gt, gt_mask, fut, conf, anchors, mcls, mreg, diag), 메타.
#   사용: CUDA_VISIBLE_DEVICES=3 HIPAD_DAF_DETERMINISTIC=1 PYTHONPATH=. python tools/teacher_splat_diff/dump_nusc.py --seed s --arm T --out DIR [--stride 10]
import argparse
import functools
import importlib
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from tools.select_splat_rescore import SCORE_THRESH, _setup, subset_indices, train_dataset  # noqa: E402
from tools.teacher_splat_diff import field as FL  # noqa: E402

CFG = "configs/nuscenes/v2_teacher/stage2/test_e3_nuim.py"
ARMS = {"O": ("off", True, True), "T": ("teacher", True, True), "S": ("teacher", True, True),
        "Td": ("teacher", False, True), "Tr": ("teacher", True, False)}   # (모드, 반사, 방향)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True); ap.add_argument("--arm", choices=list(ARMS), required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--max_samples", type=int, default=0); ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if cvd not in ("0", "2", "3") or (cvd == "0" and os.environ.get("HIPAD_ALLOW_GPU0") != "1"):
        raise SystemExit("GPU0(HIPAD_ALLOW_GPU0=1)/2/3 하나만 — GPU1 금지")
    if os.environ.get("HIPAD_DAF_DETERMINISTIC") != "1":
        raise SystemExit("HIPAD_DAF_DETERMINISTIC=1 필요")
    import torch
    torch.backends.cudnn.benchmark = False
    from mmcv.parallel import MMDataParallel
    from mmcv.runner import load_checkpoint, wrap_fp16_model
    from mmdet.apis import set_random_seed
    from mmdet.datasets import build_dataloader
    from mmdet.models import build_detector
    from torch.utils.data import Subset

    seed_dir = f"results/eval_prevfinal_m{a.seed}_ema_det_sel"
    sel_dir = os.path.join(seed_dir, "splat_rescore_trainsel")
    ckpt = open(os.path.join(sel_dir, "checkpoint.txt")).read().strip()
    opts = {}
    for kv in open(os.path.join(sel_dir, "cfg_options.txt")).read().split():
        k, v = kv.split("=", 1); opts[k] = v if v in ("splat", "box") else float(v)
    opts["cudnn_benchmark"] = False
    cfg = _setup(CFG, opts); cfg.model.pretrained = None; cfg.model.train_cfg = None
    ds = train_dataset(cfg); infos = ds.data_infos
    idx = subset_indices(infos, a.stride)
    if a.max_samples:
        idx = idx[:a.max_samples]
    toks = [infos[i]["token"] for i in idx]; scen = [infos[i]["scene_token"] for i in idx]
    fld = FL.nusc_field(toks)
    if a.arm == "S":
        rows = FL.scene_shuffle_rows(scen, seed=0)
        assert all(scen[i] != scen[rows[i]] for i in range(len(idx)))
        fld = FL.take(fld, rows)
    os.makedirs(a.out, exist_ok=True)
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
    head = model.module.head.onedecoder_head
    diff = head.plan_diffusion
    TM = importlib.import_module(type(diff).__module__.rsplit(".", 1)[0] + ".plan_diffusion_teacher")
    mode, refl, dirn = ARMS[a.arm]
    TM.TeacherSplattedPlanDiffusion.convert(diff, mode, wp_dt=0.5, teacher_reflect=refl, teacher_direction=dirn)
    pd = head.plan_decoder
    gi = [tuple(t) for t in pd.anchor_types].index(("temp", "2hz"))
    rec = {}; cap = {}
    for n_, mod_ in model.module.named_modules():   # 재선택 머리 G 적용용 계획 질의(feat16, dump_full 과 같은 hook)
        if n_.startswith("head.onedecoder_head.plan_refine.") and n_.endswith(".plan_cls_branch"):
            def hk(m_, inp, outp):
                cap["feat"] = inp[0].detach().float().cpu().numpy().copy()
            mod_.register_forward_hook(hk)
    orig = pd.select

    def rec_select(ego_output, det_output, motion_output, cls_preds, reg_preds, data):
        cmd = int(data["gt_ego_fut_cmd"].argmax(dim=-1)[0]) if cls_preds[gi].shape[1] > 1 else 0
        conf = det_output["classification"][-1].sigmoid().max(dim=-1).values[0].float()
        keep = conf >= SCORE_THRESH
        rec.update(cmd=cmd, cls=cls_preds[gi][0, cmd].detach().float().cpu(), reg=reg_preds[gi][0, cmd].detach().float().cpu(),
                   conf=conf[keep].cpu(), anchors=det_output["prediction"][-1][0][keep].detach().float().cpu(),
                   mcls=motion_output["classification"][-1].sigmoid()[0][keep].detach().float().cpu(),
                   mreg=motion_output["prediction"][-1].cumsum(-2)[0][keep][..., :pd.ego_fut_ts, :].detach().float().cpu(),
                   ncmd=int(cls_preds[gi].shape[1]))
        rec["feat"] = cap["feat"].copy()
        return orig(ego_output, det_output, motion_output, cls_preds, reg_preds, data)
    pd.select = rec_select
    dev = torch.device("cuda:0")
    loader = build_dataloader(Subset(ds, idx), samples_per_gpu=1, workers_per_gpu=a.workers, dist=False, shuffle=False)
    samples = []; t0 = time.time(); nd = dict(aligned=0.0, reflected=0.0, occ=0.0, n=0)
    for j, data in enumerate(loader):
        i = idx[j]; info = infos[i]; rec.clear()
        if mode == "teacher":
            diff.set_teacher_field(FL.to_torch(fld, j, dev))
        with torch.no_grad():
            r = model(return_loss=False, rescale=True, **data)[0]
        r = r.get("img_bbox", r)
        if "reg" not in rec:
            raise RuntimeError(f"색인 {i}: select 미호출")
        dg = None
        if mode == "teacher":
            if diff.teacher_diag is None:
                raise RuntimeError("교사 잡음 경로 미호출")
            dg = {k: float(v.float().mean()) for k, v in diff.teacher_diag.items()}
            diff.teacher_diag = None
            nd["aligned"] += dg["aligned"]; nd["reflected"] += dg["reflected"]; nd["occ"] += dg["occ"]; nd["n"] += 1
        m = np.asarray(info["gt_ego_fut_masks"], np.float32)
        samples.append(dict(idx=i, token=info["token"], scene=info["scene_token"], cmd=rec["cmd"], cls=rec["cls"],
                            reg=rec["reg"][:, :6].clone(), plan=np.asarray(r["plan_temp_2hz"], np.float32),
                            conf=rec["conf"], anchors=rec["anchors"],
                            feat16=rec["feat"][0].reshape(rec["ncmd"], 16, -1)[rec["cmd"]].astype(np.float16), mcls=rec["mcls"], mreg=rec["mreg"],
                            gt=np.asarray(info["gt_ego_fut_trajs"], np.float32).cumsum(0)[:6, :2], gt_mask=m,
                            fut=ds._get_fut_boxes(i, info) if (m == 1).all() else None, diag=dg))
        if (j + 1) % 250 == 0:
            el = time.time() - t0
            print(f"[{a.arm} s{a.seed}] {j + 1}/{len(idx)} {el:.0f}s ({el / (j + 1):.3f}s/표본) 진단 "
                  f"{ {k: round(v / max(nd['n'], 1), 4) for k, v in nd.items() if k != 'n'} }", flush=True)
    meta = dict(arm=a.arm, seed=a.seed, mode=mode, reflect=refl, direction=dirn, stride=a.stride, n=len(samples), smoke=bool(a.max_samples),
                checkpoint=ckpt, cfg_options=opts, diag_mean={k: v / max(nd["n"], 1) for k, v in nd.items() if k != "n"})
    torch.save(dict(samples=samples, **meta), os.path.join(a.out, "dump.pt.tmp"))
    os.replace(os.path.join(a.out, "dump.pt.tmp"), os.path.join(a.out, "dump.pt"))
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=1, ensure_ascii=False)
    print(f"[완료] {a.arm} s{a.seed} {len(samples)} 표본 {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
