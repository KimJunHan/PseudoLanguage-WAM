# 신규(2026-12-01): 교사 토큰 재선택 머리(문서 §7.4) — 교사 캐시 7 폴더를 601 토큰 × 256-d(fp16)로 압축해 memmap 하나로.
"""토큰 배치(고정 순서 = 학생 config teacher_folders): context(1,832 → 연속 64 구간 평균 = 64) · detection 168 · tracking 40 · motion 240 · map 68 · plan 13 · action 8.
폴더별 PCA 1536 → 256: 평균·주성분은 **train** 표본 2,000 개(시드 0 무작위)의 토큰으로만 적합(라벨 없음, val 미사용). 섞기 군도 같은 사영.
없는 파일·길이 불일치·비유한 값 → 예외(건너뛰지 않음).
산출 results/nusc_teacher_rerank_20261201/teacher/{tok_pca256.f16 (N, 601, 256), meta.npz(tokens, split, seg, folders, evr), pca.npz}
사용: python tools/nusc_teacher_rerank/build_teacher_tokens.py [--workers 16]
"""
import argparse
import os
import pickle
import time
from multiprocessing import get_context

import numpy as np

ROOT = "data/nuscenes/laq_cache"
OUT = "results/nusc_teacher_rerank_20261201/teacher"
FOLDERS = ["context", "detection", "tracking", "motion", "map", "plan", "action"]
LENS = dict(context=1832, detection=168, tracking=40, motion=240, map=68, plan=13, action=8)
NCTX = 64
D = 256
_G = {}


def load_folder(tok, f):
    import torch
    x = torch.load(os.path.join(ROOT, f, tok + ".pt"), map_location="cpu")
    h = x["hidden"].float().numpy(); m = x["attn_mask"].numpy().astype(np.float32)
    if h.shape != (LENS[f], 1536) or m.shape != (LENS[f],):
        raise RuntimeError(f"{f}/{tok}: 모양 {h.shape}")
    if f == "context":
        b = np.linspace(0, LENS[f], NCTX + 1).astype(int)
        out = []
        for k in range(NCTX):
            w = m[b[k]:b[k + 1]]
            if w.sum() <= 0:
                raise RuntimeError(f"{tok}: context 구간 {k} 마스크 0")
            out.append((h[b[k]:b[k + 1]] * w[:, None]).sum(0) / w.sum())
        h = np.stack(out)
    elif m.min() <= 0:
        raise RuntimeError(f"{f}/{tok}: 마스크 0 토큰")
    if not np.isfinite(h).all():
        raise RuntimeError(f"{f}/{tok}: 비유한")
    return h


def _init(n):
    import torch
    torch.set_num_threads(1)
    _G["mm"] = np.memmap(os.path.join(OUT, "tok_pca256.f16"), np.float16, "r+", shape=(n, 601, D))
    p = np.load(os.path.join(OUT, "pca.npz"))
    _G["pca"] = {f: (p[f + "_mean"], p[f + "_W"]) for f in FOLDERS}


def _job(arg):
    i, tok = arg
    parts = []
    for f in FOLDERS:
        mu, Wm = _G["pca"][f]
        parts.append((load_folder(tok, f) - mu) @ Wm)
    v = np.concatenate(parts)
    if np.abs(v).max() > 6e4:
        raise RuntimeError(f"{tok}: fp16 범위 초과")
    _G["mm"][i] = v.astype(np.float16)
    return i


def _fit_job(tok):
    import torch
    torch.set_num_threads(1)
    return {f: load_folder(tok, f) for f in FOLDERS}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=16); ap.add_argument("--nfit", type=int, default=2000)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    tr = [x["token"] for x in pickle.load(open("data/infos/nuscenes_infos_train.pkl", "rb"))["infos"]]
    va = [x["token"] for x in pickle.load(open("data/infos/nuscenes_infos_val.pkl", "rb"))["infos"]]
    toks = tr + va; split = np.array([0] * len(tr) + [1] * len(va), np.int8)
    if len(set(toks)) != len(toks):
        raise RuntimeError("중복 token")
    t0 = time.time()
    fit = list(np.random.default_rng(0).choice(len(tr), a.nfit, replace=False))
    with get_context("fork").Pool(a.workers) as pool:
        got = pool.map(_fit_job, [tr[k] for k in fit], chunksize=8)
    pca, evr = {}, {}
    for f in FOLDERS:
        X = np.concatenate([g[f] for g in got]).astype(np.float64)
        mu = X.mean(0); C = np.cov((X - mu).T)
        w, V = np.linalg.eigh(C); o = np.argsort(w)[::-1]
        pca[f + "_mean"] = mu.astype(np.float32); pca[f + "_W"] = V[:, o[:D]].astype(np.float32)
        evr[f] = float(w[o[:D]].sum() / w.sum())
    np.savez(os.path.join(OUT, "pca.npz"), **pca)
    print(f"PCA 적합 {time.time() - t0:.0f}s, 설명 분산 {evr}", flush=True)
    seg = np.cumsum([0] + [NCTX if f == "context" else LENS[f] for f in FOLDERS])
    np.savez(os.path.join(OUT, "meta.npz"), tokens=np.array(toks), split=split, seg=seg, folders=np.array(FOLDERS),
             evr=np.array([evr[f] for f in FOLDERS]), fit_idx=np.array(fit))
    n = len(toks)
    np.memmap(os.path.join(OUT, "tok_pca256.f16"), np.float16, "w+", shape=(n, 601, D)).flush()
    done = 0
    with get_context("fork").Pool(a.workers, initializer=_init, initargs=(n,)) as pool:
        for _ in pool.imap_unordered(_job, list(enumerate(toks)), chunksize=16):
            done += 1
            if done % 5000 == 0:
                print(f"{done}/{n} {time.time() - t0:.0f}s", flush=True)
    mm = np.memmap(os.path.join(OUT, "tok_pca256.f16"), np.float16, "r", shape=(n, 601, D))
    z = np.where(np.abs(mm[:, 0, :4]).sum(1) == 0)[0]
    if len(z):
        raise RuntimeError(f"쓰지 않은 행 {len(z)}")
    open(os.path.join(OUT, "DONE"), "w").write(f"{n} {time.time() - t0:.0f}s\n")
    print(f"[완료] {n} 표본 {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
