# 수정(2026-11-16): 선택 여유(headroom) 진단 — 신규 파일(기존 파일 무수정).
"""16 모드 전부를 GRPO 학습·gate_score 와 같은 채점기(tools/navsim/grpo_scorer.score_token, 공식 PDM 규칙 · 사람 필터 · EC 가중 0,
navtrain 지표 캐시)로 채점한다. navsim env CPU 전용, 워커 ≤ 12(이 진단 상한).
입력
  --modes <dump_eval_modes.py 의 modes.npz>   : poses16 (n,16,8,3) NAVSIM ego 프레임, sel
  또는 --rollout-dump <dump_rollout.py 의 dump.npz> --tokens-from <modes.npz> : 롤아웃 경로 덤프의 mu16(라이다 = ego)·sel 을
      modes.npz 와 같은 token 만 골라 채점(시작점 기존 덤프 재사용).
산출 --out: scores.npz(tokens, sel, raw16, resc16, subscores (n,16,8) [nc,dac,ddc,tlc,ep,ttc,lk,hc], epdms (n,16), multiplicative (n,16),
  fail_idx (n,16,7), cont (n,16,C)), manifest.json.
실행: source scripts/navsim/navsim_env.sh && $NAVSIM_PY tools/navsim/headroom/score_modes.py --modes <..>/modes.npz --out <..> --workers 12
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
from pathlib import Path

import numpy as np

HERE = Path(os.path.abspath(__file__)).parent
sys.path.insert(0, str(HERE.parent))
_S = {}


def _init(metric_cache):
    import grpo_scorer as GS
    GS._init_worker(True)
    _S.update(GS=GS, paths=GS.cache_paths(metric_cache))


def _job(job):
    tok, poses = job
    GS = _S["GS"]
    mc = GS.load_cache(_S["paths"][tok])
    o = GS.score_token(mc, GS._as_poses(poses), True, guide=False)
    return tok, np.asarray(o["subscores"]), np.asarray(o["epdms"]), np.asarray(o["multiplicative"]), np.asarray(o["fail_idx"]), \
        np.asarray(o["cont"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", default=None)
    ap.add_argument("--rollout-dump", default=None)
    ap.add_argument("--tokens-from", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--metric-cache", default=os.path.join(os.environ.get("NAVSIM_EXP_ROOT", ""), "metric_cache_navtrain"))
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    if a.workers > 12:
        raise SystemExit("워커 상한 12(공용 CPU)")
    if "navtrain" not in a.metric_cache:
        raise SystemExit("navtrain 지표 캐시만(navtest/navhard 금지)")
    import grpo_scorer as GS
    if a.modes:
        z = np.load(a.modes)
        toks = [str(t) for t in z["tokens"]]
        poses = z["poses16"].astype(np.float64)
        sel, raw, resc = z["sel"], z["raw16"], z["resc16"]
        src = os.path.abspath(a.modes)
    else:
        d = np.load(a.rollout_dump)
        d = {k: d[k] for k in ("tokens", "mu16", "sel", "raw16", "resc16")}
        want = [str(t) for t in np.load(a.tokens_from)["tokens"]]
        idx = {str(t): i for i, t in enumerate(d["tokens"])}
        miss = [t for t in want if t not in idx]
        if miss:
            raise SystemExit(f"롤아웃 덤프에 없는 token {len(miss)} 개")
        ii = np.array([idx[t] for t in want])
        toks = want
        poses = d["mu16"][ii].astype(np.float64)          # (n,16,8,2) 라이다 = ego(NAVSIM lidar2ego 회전 항등) — heading 은 _as_poses 규칙
        sel, raw, resc = d["sel"][ii], d["raw16"][ii], d["resc16"][ii]
        src = os.path.abspath(a.rollout_dump)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows = {}
    with get_context("fork").Pool(a.workers, initializer=_init, initargs=(a.metric_cache,)) as pool:
        for j, r in enumerate(pool.imap_unordered(_job, list(zip(toks, poses)), chunksize=4)):
            rows[r[0]] = r[1:]
            if (j + 1) % 500 == 0:
                print(f"[채점] {j + 1}/{len(toks)} ({time.time() - t0:.0f}s)", flush=True)
    if len(rows) != len(toks):
        raise RuntimeError(f"채점 {len(rows)} ≠ {len(toks)}")
    st = [np.stack([rows[t][k] for t in toks]) for k in range(5)]
    np.savez(out / "scores.npz", tokens=np.array(toks, "U64"), sel=sel, raw16=raw, resc16=resc, subscores=st[0], epdms=st[1],
             multiplicative=st[2], fail_idx=st[3], cont=st[4], subscore_names=np.array(GS.SUBSCORES), cont_names=np.array(GS.CONT))
    (out / "manifest.json").write_text(json.dumps(dict(source=src, n=len(toks), metric_cache=a.metric_cache, seconds=time.time() - t0,
                                                       scorer="tools/navsim/grpo_scorer.score_token(margins=True, guide=False)",
                                                       epdms="NC·DAC·DDC·TLC × (5EP+5TTC+2LK+2HC)/14 (EC 가중 0, navtrain 단일 프레임)"),
                                                  ensure_ascii=False, indent=1))
    print(f"[완료] {out} {len(toks)} 장면 {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
