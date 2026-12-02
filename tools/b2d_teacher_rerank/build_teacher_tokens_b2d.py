# 신규(2026-12-02): B2D 교사 재선택 머리 — 교사 캐시 7 폴더를 601 토큰 × 256-d(fp16) memmap 으로(tools/nusc_teacher_rerank/build_teacher_tokens.py 의 B2D 판, CPU).
"""토큰 = 교사 색인(data/bench2drive/laq_cache/_index/teacher_{A,B}.s{0,1}of2.jsonl) 전체(train 47,346 + val 2,583, 각자 out-of-fold 교사 = 학생 학습·
  폐쇄 루프와 같은 교사 폴드). 배치 = context(1,889 → 연속 64 구간 마스크 평균) · detection 168 · tracking 40 · motion 240 · map 68 · plan 13 · action 8.
폴더별 PCA 1536 → 256: train 표본 2,000 개(시드 0)의 토큰으로만 적합(라벨 없음, val 미사용). 섞기 군도 같은 사영. 온라인(에이전트)은 같은 pca.npz 사용.
없는 파일·길이 불일치·비유한 → 예외(건너뛰지 않음).
산출 results/b2d_teacher_rerank_20261202/teacher/{tok_pca256.f16 (N, 601, 256), meta.npz(tokens, split, teacher, seg, evr), pca.npz, DONE}
사용: CUDA_VISIBLE_DEVICES="" python tools/b2d_teacher_rerank/build_teacher_tokens_b2d.py [--workers 16] [--limit N --out D (시험)]
"""
import argparse
import glob
import json
import os
import sys
import time
from multiprocessing import get_context

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from common_b2d import FOLDERS, LENS, NTOK, SEG, teacher_tokens  # noqa: E402

CACHE = os.path.join(ROOT, "data/bench2drive/laq_cache")
OUT = os.path.join(ROOT, "results/b2d_teacher_rerank_20261202/teacher")
D = 256
_G = {}


def load_raw(tok):
    import torch
    h, m = {}, {}
    for f in FOLDERS:
        x = torch.load(os.path.join(CACHE, f, tok + ".pt"), map_location="cpu", weights_only=True)
        h[f] = x["hidden"].float().numpy(); m[f] = x["attn_mask"].numpy()
    return teacher_tokens(h, m)


def project(T, pca):
    parts = []
    for k, f in enumerate(FOLDERS):
        parts.append((T[SEG[k]:SEG[k + 1]] - pca[f + "_mean"]) @ pca[f + "_W"])
    v = np.concatenate(parts)
    if np.abs(v).max() > 6e4:
        raise RuntimeError("fp16 범위 초과")
    return v.astype(np.float16)


def _init(out, n):
    import torch
    torch.set_num_threads(1)
    _G["mm"] = np.memmap(os.path.join(out, "tok_pca256.f16"), np.float16, "r+", shape=(n, NTOK, D))
    p = np.load(os.path.join(out, "pca.npz")); _G["pca"] = {k: p[k].astype(np.float64) for k in p.files}


def _job(arg):
    i, tok = arg
    _G["mm"][i] = project(load_raw(tok), _G["pca"])
    return i


def _fit_job(tok):
    import torch
    torch.set_num_threads(1)
    return load_raw(tok)


def index_rows():
    rows = []
    for f in sorted(glob.glob(os.path.join(CACHE, "_index", "teacher_*.jsonl"))):
        for ln in open(f):
            d = json.loads(ln); rows.append((d["token"], d["part"].split(".")[0], d["teacher"]))
    toks = [r[0] for r in rows]
    if len(set(toks)) != len(toks):
        raise RuntimeError("교사 색인 중복 token")
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=16); ap.add_argument("--nfit", type=int, default=2000)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if os.path.exists(os.path.join(a.out, "DONE")):
        raise SystemExit("이미 완료본 있음 — 덮어쓰지 않음")
    rows = index_rows()
    if a.limit:
        rows = rows[:a.limit]
    toks = [r[0] for r in rows]; split = np.array([0 if r[1] == "train" else 1 for r in rows], np.int8)
    tr = np.where(split == 0)[0]
    t0 = time.time()
    fit = np.sort(np.random.default_rng(0).choice(tr, min(a.nfit, len(tr)), replace=False))
    with get_context("fork").Pool(a.workers) as pool:
        got = pool.map(_fit_job, [toks[k] for k in fit], chunksize=8)
    pca, evr = {}, {}
    for k, f in enumerate(FOLDERS):
        X = np.concatenate([g[SEG[k]:SEG[k + 1]] for g in got]).astype(np.float64)
        mu = X.mean(0); C = np.cov((X - mu).T); w, V = np.linalg.eigh(C); o = np.argsort(w)[::-1]
        pca[f + "_mean"] = mu.astype(np.float32); pca[f + "_W"] = V[:, o[:D]].astype(np.float32); evr[f] = float(w[o[:D]].sum() / w.sum())
    np.savez(os.path.join(a.out, "pca.npz"), **pca)
    print(f"PCA 적합 {time.time() - t0:.0f}s 설명 분산 {evr}", flush=True)
    np.savez(os.path.join(a.out, "meta.npz"), tokens=np.array(toks), split=split, teacher=np.array([r[2] for r in rows]), seg=SEG,
             folders=np.array(FOLDERS), lens=np.array([LENS[f] for f in FOLDERS]), evr=np.array([evr[f] for f in FOLDERS]), fit_idx=fit)
    n = len(toks)
    np.memmap(os.path.join(a.out, "tok_pca256.f16"), np.float16, "w+", shape=(n, NTOK, D)).flush()
    done = 0
    with get_context("fork").Pool(a.workers, initializer=_init, initargs=(a.out, n)) as pool:
        for _ in pool.imap_unordered(_job, list(enumerate(toks)), chunksize=16):
            done += 1
            if done % 5000 == 0:
                print(f"{done}/{n} {time.time() - t0:.0f}s", flush=True)
    mm = np.memmap(os.path.join(a.out, "tok_pca256.f16"), np.float16, "r", shape=(n, NTOK, D))
    z = np.where(np.abs(mm[:, 0, :4].astype(np.float32)).sum(1) == 0)[0]
    if len(z):
        raise RuntimeError(f"쓰지 않은 행 {len(z)}")
    open(os.path.join(a.out, "DONE"), "w").write(f"{n} {time.time() - t0:.0f}s\n")
    print(f"[완료] {n} 표본 {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
