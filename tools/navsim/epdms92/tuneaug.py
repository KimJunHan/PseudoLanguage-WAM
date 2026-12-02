# 신규(2026-11-27): NAVSIM EPDMS ≥ 92 — 48 후보(진행 거리 ×{1, 1.15, 0.9}) 교체 판정기 vs 16 후보 판정기 비교(navtrain tune ext 만, 로그 2 겹 교차 적합, 인과 순차).
"""변형 k16(원래 16 후보, 현재 최종과 같은 구조) / k32(+ ×1.15) / k48(+ ×1.15, ×0.9). 기준 c = 규칙 A + EC 선택(원래 16 후보).
held·navtest 는 읽지 않는다. 산출 --out/grid.json, pick_*.npy.
사용: $NAVSIM_PY tools/navsim/epdms92/tuneaug.py --seeds 0 --out results/navsim_epdms92_20261127/tuneaug_s0
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import aug48 as A  # noqa: E402
import common92 as K92  # noqa: E402
import fastsw as FS  # noqa: E402
from common92 import E, SL, TS  # noqa: E402

VARIANTS = dict(k16=(16, False, 0.0), k32=(32, True, 0.0), k48=(48, True, 0.0), k16la=(16, False, 1.0), k32la=(32, True, 1.0), k48la=(48, True, 1.0))
THETAS = [0.0, 0.005, 0.01, 0.02, 0.03]
TAB = "results/navsim_epdms92_20261127/tables"


def load_tune(seed, ec_model, lam, which="ext"):
    rule = TS.rule_of(seed)
    dirs = TS.tune_dirs(seed, which)
    chains = os.path.join(TS.W, "chains_ext.npz") if which == "ext" else os.path.join(TS.ECROOT, "chains.npz")
    ego = os.path.join(TS.W, "ego_infos_ext.npz") if which == "ext" else os.path.join(TS.ECROOT, "ego_infos_chains.npz")
    d, D, risk16, p16, risk, p = A.load48(dirs, chains, "tune", ego, seed, os.path.join(TS.HEADS[seed], "heads_x", "heads.pt"))
    os.makedirs(TAB, exist_ok=True)
    EC = A.ec48(D, os.path.join(TAB, f"ec48_tune{'' if which == 'ext' else '_old'}_s{seed}.npz"))
    A.check_kin(D, d)
    PEN = A.pen48(D, ec_model, os.path.join(TAB, f"pen48_tune{'' if which == 'ext' else '_old'}_s{seed}.npz"))
    # 정합: 원래 16 × 16 부분 = 기존 표
    EC16 = SL.ec_tables(d, os.path.join(TS.W, "tables", f"ec_tune_{which}_s{seed}.npz"))
    hp = d["prev"] >= 0
    assert np.array_equal(EC[hp][:, :16, :16], EC16[hp].astype(np.float32)), "EC48 의 16×16 ≠ 기존 EC 표"
    pen16 = SL.ec_pen_table(ec_model, SL.kin_all(d))
    assert np.allclose(PEN[hp][:, :16, :16], pen16[hp], atol=1e-6), "PEN48 의 16×16 ≠ 기존 벌점 표"
    pos = FS.positions(d)
    base, _ = A.sequential(D, d, risk16, risk, p, None, rule, PEN, lam, 16, None, pos=pos)
    ref = SL.run_sequential(d, risk16, p16, rule, pen16, lam)
    assert np.array_equal(base, ref), "기준 c 불일치"
    return dict(d=d, D=D, risk16=risk16, risk=risk, p=p, EC=EC, PEN=PEN, rule=rule, pos=pos, base=base,
                fold=np.array([SL.fold_of(lg, 2) for lg in d["log"]]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--variants", nargs="+", default=["k16", "k32", "k48"])
    ap.add_argument("--bag", type=int, default=5)
    ap.add_argument("--which", default="ext", choices=["ext", "old"], help="old = 기존 tune 9,002 token(빠른 1차 신호)")
    ap.add_argument("--thetas", type=float, nargs="+", default=THETAS)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    ec_model, lam = K92.ec_model_lam()
    grid = {}
    for s in a.seeds:
        X = load_tune(s, ec_model, lam, a.which)
        D, d = X["D"], X["d"]
        bo, be, _ = A.summarize(D, X["EC"], X["base"], X["base"])
        grid[f"base_s{s}"] = bo
        print(f"[s{s}] token {len(X['base'])} 기준 {bo['epdms']:.3f} ({time.time() - t0:.0f}s)", flush=True)
        for v in a.variants:
            Kc, aug, wla = VARIANTS[v]
            Dk = A._view(D, Kc)
            picks = {th: X["base"].copy() for th in a.thetas}
            for k in range(2):
                tr = np.where(X["fold"] != k)[0]; te = X["fold"] == k
                pca = SL.fit_pca(d["feat"][tr])
                P = A.prep(Dk, X["p"][:, :Kc], pca)
                if wla > 0:
                    Xm, y, g = A.train_rows_la(D, d, X["risk16"], X["rule"], X["p"], P, X["base"], X["PEN"], X["EC"], tr, Kc, lam, aug, wla)
                else:
                    Xm, y, g = A.train_rows(D, X["p"], P, X["base"], X["PEN"], X["EC"], tr, Kc, aug)
                mdl = SL.fit_bag(Xm, y, d["log"][g], B=a.bag, max_iter=400, lr=0.05, leaves=63)
                del Xm, y
                # 겹 k token 만(사슬은 로그 안)
                sub = {kk: (vv[te] if isinstance(vv, np.ndarray) and vv.ndim >= 1 and len(vv) == len(X["base"]) else vv) for kk, vv in D.items()}
                remap = -np.ones(len(X["base"]), int); remap[np.where(te)[0]] = np.arange(te.sum())
                sub["prev"] = np.where(D["prev"][te] >= 0, remap[np.maximum(D["prev"][te], 0)], -1)
                d16 = {kk: (vv[te] if isinstance(vv, np.ndarray) and vv.ndim >= 1 and len(vv) == len(X["base"]) else vv) for kk, vv in d.items()}
                d16["prev"] = sub["prev"]
                Ps = {kk: (vv[te] if vv is not None else None) for kk, vv in P.items()}
                pos = FS.positions(d16)
                A._VIEWS.clear()
                for th in a.thetas:
                    pk, _ = A.sequential(sub, d16, X["risk16"][te], X["risk"][te], X["p"][te], Ps, X["rule"], X["PEN"][te], lam, Kc, mdl, th, pos=pos, aug=aug)
                    picks[th][te] = pk
                A._VIEWS.clear()
                print(f"[s{s}] {v} 겹 {k} 끝 ({time.time() - t0:.0f}s)", flush=True)
            for th in a.thetas:
                o, e, eb = A.summarize(D, X["EC"], picks[th], X["base"])
                bt = E.cluster_boot(eb, e, d["log"], n=2000)
                rec = dict(d_epdms=o["epdms"] - bo["epdms"], ci=bt["ci"], switch=float((picks[th] != X["base"]).mean() * 100), aug_frac=o["aug_frac"],
                           **{f"d_{q}": o[q] - bo[q] for q in ("nc", "dac", "ddc", "tlc", "ep", "ttc", "lk", "hc", "ec")})
                grid.setdefault(f"{v}|{th}", {})[f"s{s}"] = rec
                np.save(os.path.join(a.out, f"pick_{v}_{th}_s{s}.npy"), picks[th])
                print(f"[s{s}] {v}|{th:<6} Δ {rec['d_epdms']:+.3f} [{bt['ci'][0]:+.3f},{bt['ci'][1]:+.3f}] 교체 {rec['switch']:.1f}% 늘린후보 {o['aug_frac']:.1f}% "
                      f"NC {rec['d_nc']:+.2f} DAC {rec['d_dac']:+.2f} TLC {rec['d_tlc']:+.2f} EP {rec['d_ep']:+.2f} TTC {rec['d_ttc']:+.2f} EC {rec['d_ec']:+.2f} "
                      f"({time.time() - t0:.0f}s)", flush=True)
            json.dump(grid, open(os.path.join(a.out, "grid.json"), "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
