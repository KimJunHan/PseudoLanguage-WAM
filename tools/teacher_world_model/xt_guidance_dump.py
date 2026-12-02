# 수정(2026-11-26): 사용자 지시 "이 내용 진행하자" — (iii) 유도를 실제 잡음 제거 경로 안에서(x_t 유도) 재는 새 도구.
"""판정 규칙 = docs/diffusion_world_model_2b_plan_20261126.md §3.4 (b) (측정 전 등록).
dump : 배포와 같은 추론(같은 체크포인트·config·cfg-options·결정적 경로)에서 계획 확산의 오염 앵커 x_t 에
       teacher_guidance_step 한 걸음(η, 경유점 상한 m)을 준 뒤 디코더가 그대로 복원한다. 칸 = 표본 토큰의 오라클/교사 칸.
       --arm none 은 재현 확인용(기존 기록과 같아야 한다). 기록 형식 = tools/select_splat_rescore.py dump.
score: 기준 기록(배포) 대 유도 기록 — 모드 충돌률·모드 L2 Δ(장면 붓스트랩 95 %), 배포 splat 선택 끝 지표 Δ.
사용:
  HIPAD_DAF_DETERMINISTIC=1 CUDA_VISIBLE_DEVICES=0 HIPAD_ALLOW_GPU0=1 PYTHONPATH=. python tools/teacher_world_model/xt_guidance_dump.py dump \
      --seed 0 --arm oracle --eta 10 --out results/teacher_world_model_20261126/xt_guidance/s0_oracle_eta10
  PYTHONPATH=. python tools/teacher_world_model/xt_guidance_dump.py score --seed 0 --guided results/.../s0_oracle_eta10
"""
import argparse
import functools
import json
import os
import pickle
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools/teacher_world_model"))
sys.path.insert(0, os.path.join(ROOT, "tools/vla_teacher"))
import gate_future_rescore as G  # noqa: E402

BOX = {"model.head.onedecoder_head.plan_decoder.rescore_mode": "box", "cudnn_benchmark": False}
STATS = "results/teacher_world_model_20261125/teacher_error_stats_trainrest.json"
N_BOOT = 1000


def cmd_dump(a):
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not (cvd and cvd.isdigit() and cvd not in ("1", "2") and (cvd != "0" or os.environ.get("HIPAD_ALLOW_GPU0") == "1")):
        raise SystemExit("단일 GPU 지정 필요(GPU1·2 금지, GPU0 은 HIPAD_ALLOW_GPU0=1)")
    if os.environ.get("HIPAD_DAF_DETERMINISTIC") != "1":
        raise SystemExit("기준 기록과 같은 결정적 경로 필요: HIPAD_DAF_DETERMINISTIC=1")
    import torch
    from mmcv.parallel import MMDataParallel
    from mmcv.runner import load_checkpoint
    from mmdet.apis import set_random_seed
    from mmdet.datasets import build_dataloader
    from mmdet.models import build_detector
    from torch.utils.data import Subset
    from tools.select_splat_rescore import SCORE_THRESH, _setup, subset_indices, train_dataset
    from projects.mmdet3d_plugin.models.common.gaussian_splat import box_cov
    from projects.mmdet3d_plugin.models.common import teacher_future_splat as TF
    from projects.mmdet3d_plugin.models.decoder.noise_t.diffusion import PlanTruncatedDiffusion as _PTD
    base_dir = os.path.join(ROOT, G.DUMPS[a.seed])
    ckpt = open(os.path.join(base_dir, "checkpoint.txt")).read().strip()
    os.makedirs(a.out, exist_ok=True)
    outp = os.path.join(a.out, "dump.pt")
    if os.path.exists(outp):
        raise SystemExit(f"{outp} 이미 있음 — 다른 --out")
    cfg = _setup(G.CONFIG, BOX)
    cfg.model.pretrained = None
    cfg.model.train_cfg = None
    ds = train_dataset(cfg)
    infos = ds.data_infos
    idx = subset_indices(infos, 4)
    if a.max_samples > 0:
        idx = idx[:a.max_samples]
    # 칸: 기준 기록의 토큰 전부(같은 부분집합)
    tokens = [infos[i]["token"] for i in idx]
    T_sl, L_sl = G.load_slots(tokens) if a.arm != "none" else ({}, {})
    stats = json.load(open(os.path.join(ROOT, STATS)))
    sig_tab = TF.sigma_table_from_stats(stats)
    presence = {c: v["precision_2m"] for c, v in stats["presence"].items()}
    set_random_seed(0, deterministic=False)
    model = build_detector(cfg.model, test_cfg=cfg.get("test_cfg"))
    if cfg.get("fp16", None) is not None:   # 기준 기록(select_splat_rescore dump)과 같은 평가 경로를 그대로 따른다(재현 확인 --arm none)
        from mmcv.runner import wrap_fp16_model
        wrap_fp16_model(model)
    tl = torch.load
    torch.load = functools.partial(tl, weights_only=False)
    try:
        load_checkpoint(model, ckpt, map_location="cpu")
    finally:
        torch.load = tl
    model = MMDataParallel(model, device_ids=[0]).eval()
    pd = model.module.head.onedecoder_head.plan_decoder
    diffs = [m for m in model.modules() if isinstance(m, _PTD)]
    if len(diffs) != 1:
        raise RuntimeError(f"계획 확산 모듈 {len(diffs)} 개 — 1 개여야 함")
    diff = diffs[0]
    T_STEPS = diff.ego_fut_ts
    gi = [tuple(t) for t in pd.anchor_types].index(("temp", "2hz"))
    tt = torch.arange(1, T_STEPS + 1, dtype=torch.float32) * 0.5
    cur = {}
    disp = []
    orig_fwd = diff.forward

    def guided_forward(anchor, map_memory=None):
        x_t, t_emb = orig_fwd(anchor, map_memory=map_memory)
        if a.arm == "none":
            return x_t, t_emb
        z = (T_sl if a.arm == "teacher" else L_sl)[cur["token"]]
        if not len(z["cls"]):
            disp.append(0.0)
            return x_t, t_emb
        dev = x_t.device
        B, N, D = x_t.shape
        tab = sig_tab if a.arm == "teacher" else {"mov": [G.ORACLE_SIGMA] * 4, "sta": [G.ORACLE_SIGMA] * 4}
        mu, cov, sg = TF.teacher_agent_gaussians(torch.as_tensor(z["xy"])[None].float(), torch.as_tensor(z["fut"])[None].float(),
                                                 torch.as_tensor(z["lw"][:, 0])[None].float(), torch.as_tensor(z["lw"][:, 1])[None].float(),
                                                 torch.as_tensor(z["hc"])[None].float(), torch.as_tensor(z["mv"])[None], tt, tab)
        w = (torch.tensor([[presence[c] for c in z["cls"]]]) if a.arm == "teacher" else torch.ones(1, len(z["cls"]))).float()
        ecf = lambda yaw: box_cov(pd.ego_size[0] * 1.1, pd.ego_size[1] * 1.1, yaw)  # noqa: E731
        traj = x_t.reshape(B, N, T_STEPS, 2)
        new, _ = TF.teacher_guidance_step(traj, ecf, mu.to(dev), cov.to(dev), sg.to(dev), w.to(dev), eta=a.eta, max_step=a.max_step,
                                          ego_offset=pd.rescore_ego_offset, start_yaw=pd.ego_start_yaw)
        disp.append(float((new - traj).norm(dim=-1).max()))
        return new.reshape(B, N, D).to(x_t.dtype), t_emb
    diff.forward = guided_forward
    rec = {}
    orig_select = pd.select

    def rec_select(ego_output, det_output, motion_output, cls_preds, reg_preds, data):
        cmd = int(data["gt_ego_fut_cmd"].argmax(dim=-1)[0]) if cls_preds[gi].shape[1] > 1 else 0
        conf = det_output["classification"][-1].sigmoid().max(dim=-1).values[0].float()
        keep = conf >= SCORE_THRESH
        rec.clear()
        rec.update(cls=cls_preds[gi][0, cmd].detach().float().cpu(), reg=reg_preds[gi][0, cmd].detach().float().cpu(),
                   conf=conf[keep].cpu(), anchors=det_output["prediction"][-1][0][keep].detach().float().cpu(),
                   mcls=motion_output["classification"][-1].sigmoid()[0][keep].detach().float().cpu(),
                   mreg=motion_output["prediction"][-1].cumsum(-2)[0][keep][..., :pd.ego_fut_ts, :].detach().float().cpu())
        return orig_select(ego_output, det_output, motion_output, cls_preds, reg_preds, data)
    pd.select = rec_select
    loader = build_dataloader(Subset(ds, idx), samples_per_gpu=1, workers_per_gpu=a.workers, dist=False, shuffle=False)
    samples = []
    t0 = time.time()
    for j, data in enumerate(loader):
        i = idx[j]
        info = infos[i]
        cur["token"] = info["token"]
        with torch.no_grad():
            r = model(return_loss=False, rescale=True, **data)[0]
        r = r.get("img_bbox", r)
        if not rec:
            raise RuntimeError(f"색인 {i}: select 가 불리지 않았다")
        m = np.asarray(info["gt_ego_fut_masks"], np.float32)
        samples.append(dict(idx=i, token=info["token"], cmd_rec=dict(rec), plan=np.asarray(r["plan_temp_2hz"], np.float32),
                            gt=np.asarray(info["gt_ego_fut_trajs"], np.float32).cumsum(0)[:6, :2], gt_mask=m,
                            fut=ds._get_fut_boxes(i, info) if (m == 1).all() else None))
        rec.clear()
        if (j + 1) % 500 == 0:
            el = time.time() - t0
            print(f"[{j + 1}/{len(idx)}] {el:.0f}s ({el / (j + 1):.3f}s/표본) 변위 p50 {np.median(disp) if disp else 0:.3f}", flush=True)
    torch.save(dict(samples=samples, config=G.CONFIG, checkpoint=os.path.realpath(ckpt), scene_stride=4, smoke=bool(a.max_samples),
                    n=len(samples), arm=a.arm, eta=a.eta, max_step=a.max_step,
                    xt_disp=dict(p50=float(np.median(disp)) if disp else 0.0, max=float(np.max(disp)) if disp else 0.0)),
               outp + ".tmp")
    os.replace(outp + ".tmp", outp)
    print(f"[완료] {outp}: 표본 {len(samples)} ({time.time() - t0:.0f}s)")


def cmd_score(a):
    import torch
    import gate_sweep_guidance as GS
    torch.set_num_threads(int(os.environ.get("SELECT_THREADS", "6")))
    stats = json.load(open(os.path.join(ROOT, STATS)))
    pd = GS.setup(argparse.Namespace(config=G.CONFIG))
    dump, sel, sv, lam, Sb = GS.load_seed(G.DUMPS[a.seed], stats, 0)
    gd = torch.load(os.path.join(ROOT, a.guided, "dump.pt"), map_location="cpu", weights_only=False)  # 로컬 산출물
    if os.path.realpath(gd["checkpoint"]) != os.path.realpath(dump["checkpoint"]):
        raise SystemExit("체크포인트 다름")
    gmap = {s["token"]: s for s in gd["samples"]}
    Sb = [s for s in Sb if s["token"] in gmap]
    Sg = [gmap[s["token"]] for s in Sb]
    infos = pickle.load(open(os.path.join(ROOT, "data/infos/nuscenes_infos_train.pkl"), "rb"))["infos"]  # 로컬 산출물
    scenes = np.array([infos[s["idx"]]["scene_token"] for s in Sb])
    MC, ML, EL, EC = {}, {}, {}, {}
    with torch.no_grad():
        for tag, S in (("base", Sb), ("guided", Sg)):
            mc, ml, l2s, cols = [], [], [], []
            for s in S:
                cls, reg, gt, gc, col, l2, ps, rs = GS.per_sample_base(pd, s, sv, lam)
                mc.append(float(col.amax(-1).mean())); ml.append(float(l2.mean()))
                l2s.append(l2[rs]); cols.append(col[rs])
            MC[tag], ML[tag] = np.array(mc), np.array(ml)
            EL[tag], EC[tag] = GS.cum(torch.stack(l2s).mean(0)), GS.cum(torch.stack(cols).mean(0))
    dc = MC["guided"] - MC["base"]; dl = ML["guided"] - ML["base"]
    boots = GS.scene_boot(scenes, 1, N_BOOT)
    bc = np.asarray([dc[ix].mean() for ix in boots]); bl = np.asarray([dl[ix].mean() for ix in boots])
    res = dict(guided=a.guided, arm=gd["arm"], eta=gd["eta"], max_step=gd["max_step"], xt_disp=gd["xt_disp"], n=len(Sb), smoke=gd["smoke"],
               d_mode_col=float(dc.mean()), d_mode_col_ci95=[float(np.percentile(bc, 2.5)), float(np.percentile(bc, 97.5))],
               d_mode_l2=float(dl.mean()), d_mode_l2_ci95=[float(np.percentile(bl, 2.5)), float(np.percentile(bl, 97.5))],
               base_end=dict(L2=EL["base"], col=EC["base"]), guided_end=dict(L2=EL["guided"], col=EC["guided"]),
               dL2=EL["guided"] - EL["base"], dcol=EC["guided"] - EC["base"],
               max_abs_reg_diff=float(max((Sg[k]["cmd_rec"]["reg"] - Sb[k]["cmd_rec"]["reg"]).abs().max() for k in range(len(Sb)))))
    json.dump(res, open(os.path.join(ROOT, a.guided, "score.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps(res, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dump")
    d.add_argument("--seed", type=int, required=True)
    d.add_argument("--arm", choices=["none", "oracle", "teacher"], required=True)
    d.add_argument("--eta", type=float, default=0.0)
    d.add_argument("--max_step", type=float, default=1.0)
    d.add_argument("--out", required=True)
    d.add_argument("--max_samples", type=int, default=0)
    d.add_argument("--workers", type=int, default=8)
    s = sub.add_parser("score")
    s.add_argument("--seed", type=int, required=True)
    s.add_argument("--guided", required=True)
    a = ap.parse_args()
    (cmd_dump if a.cmd == "dump" else cmd_score)(a)


if __name__ == "__main__":
    main()
