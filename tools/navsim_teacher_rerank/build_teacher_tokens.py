# 신규(2026-12-02): NAVSIM 교사 재선택 머리(docs/navsim_teacher_rerank_20261202.md) — tools/nusc_teacher_rerank/build_teacher_tokens.py 의 NAVSIM 사본.
#   수정(사본 차이): 캐시 루트·token 목록·길이만 NAVSIM 값. 압축 규칙(폴더별 PCA 1536→256, context 연속 64 구간 평균, train 2,000 표본 적합) 같음.
"""토큰 배치(학생 config teacher_folders 순서): context(1,117 → 연속 64 구간 평균 = 64) · detection 168 · tracking 40 · motion 240 · map 68 · plan 13 · action 10 = 603.
폴더별 PCA 1536 → 256: 평균·주성분은 **tune** token 2,000 개(시드 0 무작위)의 토큰으로만 적합(라벨 없음, held2·navtest·navhard 미사용). 섞기 군도 같은 사영.
token 과 캐시 루트(학생이 학습·평가 때 읽은 것과 같음): tune·held2 = data/navsim/laq_cache(navtrain, 교사 A/B 교차 배정),
navtest = data/navsim/laq_cache_tailfix_20261119, navhard = data/navsim/laq_cache_navhard_tailfix_20261119 (평가 config teacher_cache_root_eval).
없는 파일·길이 불일치·비유한 값 → 예외(건너뛰지 않음).
산출 results/navsim_teacher_rerank_20261202/teacher/{tok_pca256.f16 (N, 603, 256), meta.npz(tokens, split, seg, folders, evr), pca.npz}
"""
import argparse
import os
import time
from multiprocessing import get_context

import numpy as np

OUT = "results/navsim_teacher_rerank_20261202/teacher"
ROOTS = {0: "data/navsim/laq_cache", 1: "data/navsim/laq_cache", 2: "data/navsim/laq_cache_tailfix_20261119",
         3: "data/navsim/laq_cache_navhard_tailfix_20261119"}
SPLITS = ["tune", "held2", "navtest", "navhard"]
FOLDERS = ["context", "detection", "tracking", "motion", "map", "plan", "action"]
LENS = dict(context=1117, detection=168, tracking=40, motion=240, map=68, plan=13, action=10)
NCTX = 64
D = 256
NTOK = NCTX + sum(LENS[f] for f in FOLDERS if f != "context")
_G = {}


def load_folder(root, tok, f):
    import torch
    x = torch.load(os.path.join(root, f, tok + ".pt"), map_location="cpu")
    h = x["hidden"].float().numpy(); m = x["attn_mask"].numpy().astype(np.float32)
    if h.shape != (LENS[f], 1536) or m.shape != (LENS[f],):
        raise RuntimeError(f"{root}/{f}/{tok}: 모양 {h.shape}")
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
    _G["mm"] = np.memmap(os.path.join(OUT, "tok_pca256.f16"), np.float16, "r+", shape=(n, NTOK, D))
    p = np.load(os.path.join(OUT, "pca.npz"))
    _G["pca"] = {f: (p[f + "_mean"], p[f + "_W"]) for f in FOLDERS}


def _job(arg):
    i, tok, sp = arg
    parts = []
    for f in FOLDERS:
        mu, Wm = _G["pca"][f]
        parts.append((load_folder(ROOTS[sp], tok, f) - mu) @ Wm)
    v = np.concatenate(parts)
    if np.abs(v).max() > 6e4:
        raise RuntimeError(f"{tok}: fp16 범위 초과")
    _G["mm"][i] = v.astype(np.float16)
    return i


def _fit_job(tok):
    import torch
    torch.set_num_threads(1)
    return {f: load_folder(ROOTS[0], tok, f) for f in FOLDERS}


def token_lists():
    ch = np.load("results/navsim_epdms90_20261123/chains_ext.npz")
    tune = sorted(ch["tokens"][ch["split"] == "tune"].astype(str))
    held2 = sorted(np.load("results/navsim_teacher_rerank_20261202/chains_held2.npz")["tokens"].astype(str))
    ev = {}
    for sp in ("navtest", "navhard"):
        sets = [set(np.load(f"results/navsim_epdms91_20261130/evaldump/{sp}_s{s}/modes.npz")["tokens"].astype(str)) for s in range(3)]
        if not (sets[0] == sets[1] == sets[2]):
            raise RuntimeError(f"{sp}: 시드마다 token 집합이 다르다")
        ev[sp] = sorted(sets[0])
    return [tune, held2, ev["navtest"], ev["navhard"]]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=16); ap.add_argument("--nfit", type=int, default=2000)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    L = token_lists()
    toks = [t for l in L for t in l]; split = np.concatenate([np.full(len(l), k, np.int8) for k, l in enumerate(L)])
    # navtest 와 navhard 는 token 367 개를 공유한다(캐시 루트가 달라 행을 따로 둔다) → 행 = (분할, token). 분할 안 중복만 금지.
    for l in L:
        if len(set(l)) != len(l):
            raise RuntimeError("분할 안 중복 token")
    if set(L[0]) & set(L[1]) or (set(L[0]) | set(L[1])) & (set(L[2]) | set(L[3])):
        raise RuntimeError("navtrain(tune·held2) token 이 평가 분할과 겹친다")
    t0 = time.time()
    fit = list(np.random.default_rng(0).choice(len(L[0]), a.nfit, replace=False))
    with get_context("fork").Pool(a.workers) as pool:
        got = pool.map(_fit_job, [L[0][k] for k in fit], chunksize=8)
    pca, evr = {}, {}
    for f in FOLDERS:
        X = np.concatenate([g[f] for g in got]).astype(np.float64)
        mu = X.mean(0); C = np.cov((X - mu).T)
        w, V = np.linalg.eigh(C); o = np.argsort(w)[::-1]
        pca[f + "_mean"] = mu.astype(np.float32); pca[f + "_W"] = V[:, o[:D]].astype(np.float32)
        evr[f] = float(w[o[:D]].sum() / w.sum())
    del got
    np.savez(os.path.join(OUT, "pca.npz"), **pca)
    print(f"PCA 적합 {time.time() - t0:.0f}s, 설명 분산 {evr}", flush=True)
    seg = np.cumsum([0] + [NCTX if f == "context" else LENS[f] for f in FOLDERS])
    assert seg[-1] == NTOK
    np.savez(os.path.join(OUT, "meta.npz"), tokens=np.array(toks), split=split, split_names=np.array(SPLITS), seg=seg, folders=np.array(FOLDERS),
             evr=np.array([evr[f] for f in FOLDERS]), fit_idx=np.array(fit))
    n = len(toks)
    np.memmap(os.path.join(OUT, "tok_pca256.f16"), np.float16, "w+", shape=(n, NTOK, D)).flush()
    done = 0
    with get_context("fork").Pool(a.workers, initializer=_init, initargs=(n,)) as pool:
        for _ in pool.imap_unordered(_job, [(i, t, int(s)) for i, (t, s) in enumerate(zip(toks, split))], chunksize=16):
            done += 1
            if done % 5000 == 0:
                print(f"{done}/{n} {time.time() - t0:.0f}s", flush=True)
    mm = np.memmap(os.path.join(OUT, "tok_pca256.f16"), np.float16, "r", shape=(n, NTOK, D))
    z = np.where(np.abs(mm[:, 0, :4].astype(np.float32)).sum(1) == 0)[0]
    if len(z):
        raise RuntimeError(f"쓰지 않은 행 {len(z)}")
    open(os.path.join(OUT, "DONE"), "w").write(f"{n} {time.time() - t0:.0f}s\n")
    print(f"[완료] {n} 표본 {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
