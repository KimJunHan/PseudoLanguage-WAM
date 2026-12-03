# 수정(2026-12-03): v4H 학생 context 층 선택 — 층별 탐침 학습·held 평가(사전 등록 docs/teacher_v4h_layer_select_prereg_20261203.md §3–4). 새 파일.
"""사용: python tools/teacher_v4h/layer_sweep_probe.py --layer 18 [--root data/nuscenes/v4h_layer_sweep] [--out results/teacher_v4h_20261203/layer_select]
       python tools/teacher_v4h/layer_sweep_probe.py --select   # 모든 층 결과 → 선택 규칙 적용 → selected_layer.json"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "tools/vla_teacher")); sys.path.insert(0, os.path.join(ROOT, "tools/teacher_v4")); sys.path.insert(0, HERE)
import head_v4h as H  # noqa: E402
import sft_common as S  # noqa: E402
import sft_v4h as SH  # noqa: E402
from layer_sweep_extract import LAYERS, OUT as SWEEP  # noqa: E402

OUT = os.path.join(ROOT, "results/teacher_v4h_20261203/layer_select")
CFG = dict(n_layers=2, n_q=100, batch=8, steps=3000, lr=2e-4, wd=0.01, warmup=100, clip=1.0, seed=0, eval_batch=8,
           score_thr=0.3, match_m=2.0, moving_mps=0.5, tie_rel=0.01)


def ap_and_mae(dets, gts):
    """dets: [(b, score, cls, x, y, r_c, speed)], gts: list of dict(cls, box, r_c, vel). 클래스 일치·중심 2 m 탐욕 매칭(점수 순)."""
    import numpy as np
    n_gt = sum(len(g["cls"]) for g in gts)
    dets = sorted(dets, key=lambda d: -d[1])
    used = [np.zeros(len(g["cls"]), bool) for g in gts]
    tp = np.zeros(len(dets)); dist_err, spd_err = [], []
    for i, (b, s, c, x, y, rc, sp) in enumerate(dets):
        g = gts[b]
        if len(g["cls"]) == 0:
            continue
        d = np.hypot(g["box"][:, 0] - x, g["box"][:, 1] - y)
        d[(g["cls"] != c) | used[b]] = np.inf
        j = int(np.argmin(d))
        if d[j] <= CFG["match_m"]:
            used[b][j] = True; tp[i] = 1
            if s >= CFG["score_thr"]:
                dist_err.append(abs(rc - g["r_c"][j]))
                v = g["vel"][j]
                if np.isfinite(v).all() and np.hypot(*v[:2]) >= CFG["moving_mps"]:
                    spd_err.append(abs(sp - np.hypot(*v[:2])))
    ctp = np.cumsum(tp); rec = ctp / max(n_gt, 1); prec = ctp / np.arange(1, len(dets) + 1)
    mp = np.maximum.accumulate(prec[::-1])[::-1] if len(prec) else prec
    r_prev, ap = 0.0, 0.0
    for r, p in zip(rec, mp):
        ap += (r - r_prev) * p; r_prev = r
    return dict(ap=float(ap), dist_mae=float(np.mean(dist_err)) if dist_err else None, n_dist=len(dist_err),
                moving_speed_mae=float(np.mean(spd_err)) if spd_err else None, n_moving=len(spd_err), n_gt=int(n_gt))


def run(layer, root, out):
    import numpy as np
    import torch
    dev = S.require_gpu_env()
    sp = json.load(open(Path(root) / "split.json"))
    gt_all = SH.head_gt("train")

    def load(toks):
        f = torch.stack([torch.load(Path(root) / f"L{layer}" / f"{t}.pt", weights_only=True) for t in toks])
        r = torch.stack([torch.load(Path(root) / "rays" / f"{t}.pt", weights_only=True) for t in toks])
        return f, r
    t0 = time.time()
    Ff, Rf = load(sp["fit"]); Fh, Rh = load(sp["held"])
    print(f"[probe L{layer}] 적재 fit {tuple(Ff.shape)} held {tuple(Fh.shape)} ({time.time() - t0:.0f}s)", flush=True)
    G = lambda t: {k: v for k, v in gt_all[t].items() if k not in ("calib", "scene")}  # noqa: E731
    torch.manual_seed(CFG["seed"])
    head = H.RegHead3D(n_layers=CFG["n_layers"], n_q=CFG["n_q"], seed=CFG["seed"]).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=CFG["lr"], weight_decay=CFG["wd"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / CFG["warmup"]) * 0.5 * (1 + math.cos(math.pi * min(s, CFG["steps"]) / CFG["steps"])))
    g = torch.Generator().manual_seed(CFG["seed"])
    n = len(sp["fit"]); perm = torch.randperm(n, generator=g); pi = 0
    log = []
    head.train()
    for step in range(CFG["steps"]):
        if pi + CFG["batch"] > n:
            perm = torch.randperm(n, generator=g); pi = 0
        ix = perm[pi:pi + CFG["batch"]]; pi += CFG["batch"]
        feats = Ff[ix].to(dev, non_blocking=True).float(); rays = Rf[ix].to(dev).float()
        gts = [H.gt_to_device(G(sp["fit"][i]), dev) for i in ix.tolist()]
        loss, parts = H.set_loss(head(feats, rays), gts)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"L{layer} step {step}: 비유한 손실 — 원인 진단 필요(건너뛰지 않음)")
        opt.zero_grad(set_to_none=True); loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(head.parameters(), CFG["clip"])
        if not torch.isfinite(gn):
            raise FloatingPointError(f"L{layer} step {step}: 비유한 기울기")
        opt.step(); sched.step()
        if step % 100 == 0 or step == CFG["steps"] - 1:
            log.append(dict(step=step, loss=float(loss), **parts))
            print(f"  L{layer} step {step} loss {float(loss):.4f} ({time.time() - t0:.0f}s)", flush=True)
    head.eval()
    losses, dets, gl = [], [], []
    with torch.no_grad():
        for s in range(0, len(sp["held"]), CFG["eval_batch"]):
            toks = sp["held"][s:s + CFG["eval_batch"]]
            outs = head(Fh[s:s + len(toks)].to(dev).float(), Rh[s:s + len(toks)].to(dev).float())
            gts = [H.gt_to_device(G(t), dev) for t in toks]
            l, _ = H.set_loss(outs, gts)
            losses.append(float(l))
            for b, t in enumerate(toks):
                d = H.decode(outs, b)
                bi = len(gl); gl.append({k: np.asarray(v) for k, v in G(t).items()})
                dets += [(bi, float(d["score"][q]), int(d["cls"][q]), float(d["x"][q]), float(d["y"][q]), float(d["r_c"][q]), float(d["speed"][q]))
                         for q in range(len(d["score"]))]
    res = dict(layer=layer, held_loss=float(np.mean(losses)), **ap_and_mae(dets, gl), cfg=CFG, n_fit=len(sp["fit"]), n_held=len(sp["held"]),
               train_log=log, seconds=round(time.time() - t0))
    Path(out).mkdir(parents=True, exist_ok=True)
    p = Path(out) / f"probe_L{layer}.json"; tmp = p.with_name(p.name + ".tmp")
    json.dump(res, open(tmp, "w"), indent=1); os.replace(tmp, p)
    print(f"[probe L{layer}] held_loss {res['held_loss']:.4f} AP {res['ap']:.4f} dist_MAE {res['dist_mae']} mov_speed_MAE {res['moving_speed_mae']} ({res['seconds']}s)", flush=True)


def select(out):
    rs = {k: json.load(open(Path(out) / f"probe_L{k}.json")) for k in LAYERS}
    best = min(r["held_loss"] for r in rs.values())
    ok = [k for k in LAYERS if rs[k]["held_loss"] <= (1 + CFG["tie_rel"]) * best]
    L = min(ok)
    doc = dict(selected_layer=L, rule="held set loss 최저, 최저 대비 1% 이내면 가장 얕은 층", best_loss=best,
               best_layer=min(LAYERS, key=lambda k: rs[k]["held_loss"]), within_tie=ok,
               table={k: {m: rs[k][m] for m in ("held_loss", "ap", "dist_mae", "moving_speed_mae", "n_dist", "n_moving")} for k in LAYERS},
               inference_lm_layers=max(L, 18), inference_cost_vs_18=max(L, 18) / 18)
    p = Path(out) / "selected_layer.json"; tmp = p.with_name(p.name + ".tmp")
    json.dump(doc, open(tmp, "w"), indent=1); os.replace(tmp, p)
    print(json.dumps(doc, indent=1), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int)
    ap.add_argument("--select", action="store_true")
    ap.add_argument("--root", default=SWEEP)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--steps", type=int, default=0, help="스모크 전용(사전 등록값 3000 을 바꾸면 결과로 쓰지 않음)")
    a = ap.parse_args()
    if a.steps:
        CFG["steps"] = a.steps
    if a.select:
        select(a.out)
    else:
        if a.layer not in LAYERS:
            raise SystemExit(f"--layer {a.layer} not in {LAYERS}")
        run(a.layer, a.root, a.out)
