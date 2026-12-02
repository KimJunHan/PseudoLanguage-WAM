# 신규(2026-12-01): T1-G — 교사 궤적(실제 τ_T·섞기 τ_S) 채점. score_chain_states.py 와 같은 채점기(grpo_scorer.score_token margins=True guide=False,
#   navtrain 지표 캐시). 기존 소스 무수정. docs/teacher_linked_splat_meanflow_20261201.md §2.2.
"""--smoke N: 앞 N token 에서 [16 저장 후보 + τ_T + τ_S] 함께 채점 → 16 개가 저장 EPDMS(시드 0 덤프)와 1e-9 안, τ_T·τ_S 를 [τ_T, τ_S] 묶음으로
따로 채점한 값과 1e-9 안인지 단언(후보 독립성). 본 실행: token 마다 [τ_T, τ_S] 묶음 하나 채점.
산출 --out npz: tokens, epdms (n,2), sub (n,2,8)  (열 0 = τ_T, 1 = τ_S)
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import json
import sys
import time
from multiprocessing import get_context

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
_S = {}


def _init(mc):
    import grpo_scorer as GS
    GS._init_worker(True)
    _S.update(GS=GS, paths=GS.cache_paths(mc))


def _job(job):
    tok, cands = job
    GS = _S["GS"]
    o = GS.score_token(GS.load_cache(_S["paths"][tok]), GS._as_poses(cands), True, guide=False)
    return tok, np.asarray(o["epdms"]), np.asarray(o["subscores"])


def run(jobs, mc, workers):
    out = {}
    t0 = time.time()
    with get_context("fork").Pool(workers, initializer=_init, initargs=(mc,)) as pool:
        for j, r in enumerate(pool.imap_unordered(_job, jobs, chunksize=4)):
            out[r[0]] = r[1:]
            if (j + 1) % 2000 == 0:
                print(f"[채점] {j + 1}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--metric-cache", default=os.path.join(os.environ.get("NAVSIM_EXP_ROOT", ""), "metric_cache_navtrain"))
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--smoke", type=int, default=0)
    a = ap.parse_args()
    if a.workers > 12 or "navtrain" not in a.metric_cache:
        raise SystemExit("워커 ≤ 12, navtrain 지표 캐시만")
    z = np.load(a.traj)
    toks = [str(t) for t in z["tokens"]]
    TS_ = np.concatenate([z["poses_T"], z["poses_S"]], 1).astype(np.float64)   # (n,2,8,3)
    t0 = time.time()
    if a.smoke:
        sys.path.insert(0, os.path.join(HERE, "..", "epdms92"))
        from common92 import SL, TS
        d = SL.load_multi(TS.tune_dirs(0, "ext"), os.path.join(TS.W, "chains_ext.npz"), "tune", os.path.join(TS.W, "ego_infos_ext.npz"))
        assert (d["tokens"] == z["tokens"]).all()
        idx = np.arange(a.smoke)
        big = run([(toks[i], np.concatenate([d["poses"][i], TS_[i]], 0)) for i in idx], a.metric_cache, a.workers)
        sm = run([(toks[i], TS_[i]) for i in idx], a.metric_cache, a.workers)
        d16 = max(float(np.abs(big[toks[i]][0][:16] - d["epdms"][i]).max()) for i in idx)
        dts = max(float(np.abs(big[toks[i]][0][16:] - sm[toks[i]][0]).max()) for i in idx)
        dsub = max(float(np.abs(big[toks[i]][1][:16] - d["sub"][i]).max()) for i in idx)
        res = dict(n=len(idx), max_diff_16_vs_stored=d16, max_diff_sub16=dsub, max_diff_extra_batch_vs_alone=dts, seconds=time.time() - t0)
        print(json.dumps(res), flush=True)
        if not (d16 <= 1e-9 and dts <= 1e-9 and dsub <= 1e-9):
            raise SystemExit("후보 독립성 점검 실패 — 원인 확인 전 진행 금지")
        json.dump(res, open(a.out + ".smoke.json", "w"), indent=1)
        return
    r = run(list(zip(toks, TS_)), a.metric_cache, a.workers)
    if len(r) != len(toks):
        raise RuntimeError("채점 누락")
    ep = np.stack([r[t][0] for t in toks]); sub = np.stack([r[t][1] for t in toks])
    if not np.isfinite(ep).all():
        raise RuntimeError("비유한 EPDMS")
    np.savez(a.out, tokens=z["tokens"], epdms=ep, sub=sub)
    print(f"[완료] {len(toks)} token {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
