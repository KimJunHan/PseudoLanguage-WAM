# 신규(2026-12-01): §7 — 교사 캐시 은닉 상태 풀링(plan·action·detection·map, attn_mask 가중 평균) → (n, 4·1536) float32.
"""사용: pool_cache.py --root data/navsim/laq_cache --tokens <npz key tokens> --out <npz> [--workers 8]
없는 token 은 건너뛰지 않고 예외(원인 확인)."""
import argparse
import os
import time
from multiprocessing import get_context

import numpy as np

FOLDERS = ("plan", "action", "detection", "map")
_R = {}


def _job(tok):
    import torch
    torch.set_num_threads(1)
    out = []
    for f in FOLDERS:
        p = os.path.join(_R["root"], f, tok + ".pt")
        if not os.path.exists(p):
            raise FileNotFoundError(p)
        x = torch.load(p, map_location="cpu")
        h = x["hidden"].float(); m = x["attn_mask"].float()
        if m.sum() <= 0:
            raise RuntimeError(f"{p}: 마스크 0")
        out.append(((h * m[:, None]).sum(0) / m.sum()).numpy())
    return tok, np.concatenate(out).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--tokens", required=True, help="npz 파일(키 tokens)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    toks = [str(t) for t in np.load(a.tokens)["tokens"]]
    toks = list(dict.fromkeys(toks))
    _R["root"] = a.root
    t0 = time.time(); res = {}
    with get_context("fork").Pool(a.workers) as pool:
        for i, (t, v) in enumerate(pool.imap_unordered(_job, toks, chunksize=16)):
            res[t] = v
            if (i + 1) % 5000 == 0:
                print(f"{i + 1}/{len(toks)} {time.time() - t0:.0f}s", flush=True)
    X = np.stack([res[t] for t in toks])
    if not np.isfinite(X).all():
        raise RuntimeError("비유한 풀링")
    np.savez(a.out, tokens=np.array(toks), X=X, folders=np.array(FOLDERS))
    print(f"[완료] {X.shape} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
