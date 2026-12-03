# 신규(2026-12-03 18:3x): C2-SG 덧붙임 5 — scenereset val 기록 → C2-SG 입력 배열(prep.py 와 같은 형식, split = 2 전부) + val 교사 조건.
"""입력: results/c2_sg_20261203/val/dump_s{s}/dump.pt (tools/c2_sg/dump_full_sr.py)
        results/c2_sg_20261203/val/prep_s{s}_val.npz (tools/nusc_teacher_rerank/prep.py --dump/--out, 후보 L2·충돌·splat P)
        data/infos/nuscenes_infos_val.pkl
산출: results/c2_sg_20261203/val/data/data_s{s}.npz, (처음 한 번) teacher_cond.npz — sg.Data 가 그대로 읽는 형식.
사용: CUDA_VISIBLE_DEVICES="" python tools/c2_sg/prep_val.py --seed s"""
import argparse
import os
import pickle
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
V = "results/c2_sg_20261203/val"
A = 384
RW = "results/nusc_teacher_rerank_20261201"


def teacher_cond(tokens, trow, out):
    from tools.nusc_ggs_rerank import ggs_field as GF
    meta = np.load(f"{RW}/teacher/meta.npz")
    seg = meta["seg"]; fol = list(meta["folders"])
    if not (meta["tokens"][trow] == tokens).all():
        raise RuntimeError("교사 행 번호 불일치")
    mm = np.memmap(f"{RW}/teacher/tok_pca256.f16", np.float16, "r", shape=(len(meta["tokens"]), 601, 256))
    N = len(tokens); tok = np.zeros((N, 12, 256), np.float16)
    keep = [fol.index(f) for f in ("context", "map", "plan", "action")]
    di = fol.index("detection")
    for b0 in range(0, N, 1024):
        r = trow[b0:b0 + 1024]
        o = np.argsort(r); x = np.asarray(mm[r[o]], np.float32); x = x[np.argsort(o)]
        parts = [x[:, seg[k]:seg[k + 1]].mean(1, keepdims=True) for k in keep]
        parts.append(x[:, seg[di]:seg[di + 1]].reshape(len(r), 8, 21, 256).mean(2))
        tok[b0:b0 + len(r)] = np.concatenate(parts, 1).astype(np.float16)
    f = GF.teacher_field(list(tokens))
    g = f["geom"]; m = f["mean0"]
    sig = np.sqrt(np.clip(np.trace(f["cov0"], axis1=-2, axis2=-1), 0, None))
    geo = np.stack([m[..., 0] / 50, m[..., 1] / 50, g[..., 0], g[..., 1], g[..., 3], g[..., 4], g[..., 5], g[..., 6] * (g[..., 9] == 0),
                    g[..., 7], np.minimum(sig / 5, 4.0), g[..., 9]], -1).astype(np.float32)
    geo[~f["valid"]] = 0
    if not np.isfinite(geo).all():
        raise RuntimeError("비유한 교사 조건")
    np.savez(out, tokens=tokens, tok=tok, geo=geo, kind=f["kind"], valid=f["valid"])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, required=True); a = ap.parse_args()
    import torch
    torch.set_num_threads(8)
    from tools.c2_sg.splat import boxes_occ
    os.chdir(ROOT)
    os.makedirs(f"{V}/data", exist_ok=True)
    z = np.load(f"{V}/prep_s{a.seed}_val.npz")
    d = torch.load(f"{V}/dump_s{a.seed}/dump.pt", map_location="cpu", weights_only=False)["samples"]
    infos = pickle.load(open("data/infos/nuscenes_infos_val.pkl", "rb"))["infos"]
    N = len(d)
    tok = np.array([x["token"] for x in d])
    if not (tok == z["tokens"]).all():
        raise RuntimeError("dump 와 prep 표본 순서 불일치")
    anc = np.zeros((N, A, 11), np.float32); conf = np.zeros((N, A), np.float32); mcls = np.zeros((N, A, 6), np.float32)
    mreg = np.zeros((N, A, 6, 6, 2), np.float16); am = np.zeros((N, A), bool); nmax = 0
    for i, x in enumerate(d):
        c = x["conf"].numpy(); o = np.argsort(-c, kind="stable")[:A]; m = len(o); nmax = max(nmax, len(c))
        anc[i, :m] = x["anchors"].numpy()[o]; conf[i, :m] = c[o]; mcls[i, :m] = x["mcls"].numpy()[o]
        mreg[i, :m] = x["mreg"].numpy()[o]; am[i, :m] = True
    if nmax > A:
        raise RuntimeError(f"검출 {nmax} > A {A} — 잘림")
    occ = np.zeros((N, 4, 64, 64), np.uint8)
    for b0 in range(0, N, 256):
        idx = range(b0, min(N, b0 + 256))
        cur = []
        for i in idx:
            info = infos[d[i]["idx"]]
            assert info["token"] == tok[i]
            cur.append(np.asarray(info["gt_boxes"], np.float32)[np.asarray(info["valid_flag"], bool)])
        chans = [boxes_occ(cur)]
        for t in (1, 3, 5):
            fb = [(d[i]["fut"][t] if (d[i]["fut"] is not None and len(d[i]["fut"]) > t) else np.zeros((0, 7), np.float32)) for i in idx]
            chans.append(boxes_occ(fb))
        occ[b0:b0 + len(idx)] = (torch.cat(chans, 1).clamp(0, 1) * 255).round().to(torch.uint8).numpy()
    base = (torch.nn.functional.logsigmoid(torch.as_tensor(z["cls"])) + float(z["lam"]) * torch.log((1 - torch.as_tensor(z["PS"])).clamp_min(1e-6))).numpy()
    agree = float((base.argmax(1) == z["sel_dep"]).mean())
    if agree < 0.999:
        raise RuntimeError(f"배포 점수 재현 실패 {agree}")
    gt = np.stack([np.asarray(x["gt"], np.float32) for x in d]); reg = np.stack([x["reg"].numpy() for x in d]).astype(np.float32)
    np.savez(f"{V}/data/data_s{a.seed}.npz", tokens=tok, scene=z["scene"], split=np.full(N, 2), ev=z["ev"], trow=z["trow"], anc=anc, conf=conf,
             mcls=mcls, mreg=mreg, amask=am, occ=occ, reg=reg, base=base.astype(np.float32), L2=z["L2"], COL=z["COL"], gt=gt, X0=z["X0"],
             sel_dep=z["sel_dep"])
    tc = f"{V}/data/teacher_cond.npz"
    if os.path.exists(tc):
        if not (np.load(tc)["tokens"] == tok).all():
            raise RuntimeError("시드 간 val 표본 순서 다름")
    else:
        teacher_cond(tok, z["trow"], tc)
    print(f"[prep_val s{a.seed}] 끝 N={N} ev {int(z['ev'].sum())} 검출 최대 {nmax} 배포 점수 일치 {agree:.4f}", flush=True)


if __name__ == "__main__":
    main()
