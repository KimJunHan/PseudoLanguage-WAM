# 신규(2026-11-27): NAVSIM EPDMS ≥ 92 — 교체 판정기 개선안 비교(navtrain tune ext 분할만, 로그 2 겹 교차 적합, 인과 순차 평가). held·navtest 안 읽음.
"""변형: 특징 묶음(+ctx), 시드 묶음 학습(pool: 3 시드 tune 행을 같은 로그 겹으로 합쳐 학습, feat PCA 대신 코사인), GBDT 크기.
기준 = c(규칙 A + EC 선택). 결과: 시드별·변형별·θ 별 ΔEPDMS(대 c), 하위 점수 변화, 교체율 → --out/grid.json.
사용: $NAVSIM_PY tools/navsim/epdms92/tune92.py --variants ref ctx --seeds 0 --out results/navsim_epdms92_20261127/tune_s0
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common92 as K  # noqa: E402
import fastsw as FS  # noqa: E402
from common92 import E, SL, TS  # noqa: E402

BASEG = ("risk", "score", "len", "traj", "ego", "ecpen")
VARIANTS = {
    "ref": dict(groups=BASEG + ("feat",), pool=False, leaves=63, max_iter=400, lr=0.05),
    "ctx": dict(groups=BASEG + ("feat", "ctx"), pool=False, leaves=63, max_iter=400, lr=0.05),
    "ctx_big": dict(groups=BASEG + ("feat", "ctx"), pool=False, leaves=127, max_iter=800, lr=0.05),
    "cos": dict(groups=BASEG + ("featcos",), pool=False, leaves=63, max_iter=400, lr=0.05),
    "pool": dict(groups=BASEG + ("featcos",), pool=True, leaves=63, max_iter=400, lr=0.05),
    "pool_ctx": dict(groups=BASEG + ("featcos", "ctx"), pool=True, leaves=63, max_iter=400, lr=0.05),
    "stack": dict(groups=BASEG + ("feat", "ctx", "stack"), pool=False, leaves=63, max_iter=400, lr=0.05),
    "pool_ctx_big": dict(groups=BASEG + ("featcos", "ctx"), pool=True, leaves=127, max_iter=800, lr=0.05),
}
THETAS = [0.0, 0.005, 0.01, 0.02, 0.03]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=["ref", "ctx"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0], help="평가 시드")
    ap.add_argument("--bag", type=int, default=5)
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--thetas", type=float, nargs="+", default=THETAS)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    ec_model, lam = K.ec_model_lam()
    need_pool = any(VARIANTS[v]["pool"] for v in a.variants)
    load_seeds = sorted(set(a.seeds) | ({0, 1, 2} if need_pool else set()))
    S = {}
    for s in load_seeds:
        rule = TS.rule_of(s)
        d, EC, risk, p, pen = TS.load_seed(s, "ext", ec_model)
        pos = FS.positions(d)
        base = FS.sequential(d, risk, p, None, rule, pen, lam, pos=pos)
        if s == load_seeds[0]:
            ref = SL.run_sequential(d, risk, p, rule, pen, lam)
            assert np.array_equal(base, ref), "벡터 기준 선택 ≠ switch_lib"
            import pickle
            sw = pickle.load(open(os.path.join(K.FINAL, f"switch_s{s}.pkl"), "rb"))
            FS.check_equiv(d, risk, p, pen, rule, lam, sw)
        bo, be, _ = E.evaluate(d, base, EC)
        fold = np.array([SL.fold_of(lg, a.k) for lg in d["log"]])
        S[s] = dict(d=d, EC=EC, risk=risk, p=p, pen=pen, rule=rule, pos=pos, base=base, bo=bo, be=be, fold=fold)
        print(f"[s{s}] token {len(base)} 기준 {bo['epdms']:.3f} ({time.time() - t0:.0f}s)", flush=True)
    if need_pool:
        for s in load_seeds[1:]:
            assert np.array_equal(S[s]["d"]["tokens"], S[load_seeds[0]]["d"]["tokens"]), "시드 사이 tune token 순서가 다르다"
    grid = {f"base_s{s}": S[s]["bo"] for s in a.seeds}
    for v in a.variants:
        cfg = VARIANTS[v]; gs = cfg["groups"]
        kw = dict(max_iter=cfg["max_iter"], lr=cfg["lr"], leaves=cfg["leaves"])
        picks = {s: {th: S[s]["base"].copy() for th in a.thetas} for s in a.seeds}
        for k in range(a.k):
            train_seeds = [0, 1, 2] if cfg["pool"] else None
            P_tr, models = {}, {}
            stk = {}

            def rows_of(t):
                X = S[t]
                tr = np.where(X["fold"] != k)[0]
                pca = SL.fit_pca(X["d"]["feat"][tr]) if "feat" in gs else None
                P = FS.prep(X["d"], X["p"], pca)
                if "stack" in gs:
                    st, _ = FS.stack_table(X["d"], X["p"], P, tr, np.where(X["fold"] == k)[0], X["d"]["log"])
                    P["stack"] = st; stk[t] = st
                Xm, y, g = FS.train_rows(X["d"], X["p"], P, X["base"], X["pen"], X["EC"], tr, gs)
                return Xm, y, X["d"]["log"][g], pca
            if cfg["pool"]:
                parts = [rows_of(t) for t in train_seeds]
                Xm = np.concatenate([q[0] for q in parts]); y = np.concatenate([q[1] for q in parts])
                gl = np.concatenate([q[2] for q in parts])
                mdl = SL.fit_bag(Xm, y, gl, B=a.bag, **kw) if a.bag > 1 else SL.fit_switch(Xm, y, **kw)
                for s in a.seeds:
                    models[s] = (mdl, None)
            else:
                for s in a.seeds:
                    Xm, y, gl, pca = rows_of(s)
                    mdl = SL.fit_bag(Xm, y, gl, B=a.bag, **kw) if a.bag > 1 else SL.fit_switch(Xm, y, **kw)
                    models[s] = (mdl, pca)
            print(f"[{v}] 겹 {k} 학습 끝 ({time.time() - t0:.0f}s)", flush=True)
            for s in a.seeds:
                X = S[s]; te = X["fold"] == k
                sub = {kk: (vv[te] if isinstance(vv, np.ndarray) and len(vv) == len(X["base"]) else vv) for kk, vv in X["d"].items()}
                remap = -np.ones(len(X["base"]), int); remap[np.where(te)[0]] = np.arange(te.sum())
                sub["prev"] = np.where(X["d"]["prev"][te] >= 0, remap[np.maximum(X["d"]["prev"][te], 0)], -1)
                assert (sub["prev"][X["d"]["prev"][te] >= 0] >= 0).all()
                mdl, pca = models[s]
                P = FS.prep(sub, X["p"][te], pca)
                if "stack" in gs:
                    P["stack"] = stk[s][te]
                    assert np.isfinite(P["stack"]).all()
                pos = FS.positions(sub)
                for th in a.thetas:
                    picks[s][th][te] = FS.sequential(sub, X["risk"][te], X["p"][te], P, X["rule"], X["pen"][te], lam, mdl, th, gs, "riskcap", pos=pos)
        for s in a.seeds:
            X = S[s]
            for th in a.thetas:
                o, e, _ = E.evaluate(X["d"], picks[s][th], X["EC"])
                bt = E.cluster_boot(X["be"], e, X["d"]["log"], n=2000)
                rec = dict(d_epdms=o["epdms"] - X["bo"]["epdms"], ci=bt["ci"], switch=float((picks[s][th] != X["base"]).mean() * 100),
                           **{f"d_{q}": o[q] - X["bo"][q] for q in ("nc", "dac", "ddc", "tlc", "ep", "ttc", "lk", "hc", "ec")})
                grid.setdefault(f"{v}|{th}", {})[f"s{s}"] = rec
                np.save(os.path.join(a.out, f"pick_{v}_{th}_s{s}.npy"), picks[s][th])
                print(f"[s{s}] {v}|{th:<6} Δ {rec['d_epdms']:+.3f} [{bt['ci'][0]:+.3f},{bt['ci'][1]:+.3f}] 교체 {rec['switch']:.1f}% "
                      f"NC {rec['d_nc']:+.2f} DAC {rec['d_dac']:+.2f} TLC {rec['d_tlc']:+.2f} EP {rec['d_ep']:+.2f} TTC {rec['d_ttc']:+.2f} EC {rec['d_ec']:+.2f} "
                      f"({time.time() - t0:.0f}s)", flush=True)
        json.dump(grid, open(os.path.join(a.out, "grid.json"), "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
