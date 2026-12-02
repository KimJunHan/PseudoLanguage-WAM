# 신규(2026-11-27): NAVSIM EPDMS ≥ 92 — tune 에서 고른 판정기 변형 1 개를 tune ext 전체로 학습하고 held 를 1 회 평가(현재 최종 대비).
"""--variant/--theta 는 docs/navsim_epdms92_20261127.md §0 규칙으로 tune 에서 고른 값만. held 는 이 스크립트에서 설정 하나로만 읽는다.
비교 대상 = 현재 최종(epdms90 final/switch_s{s}.pkl, θ 0.01). 산출 --out/held_eval.json, switch92_s{s}.pkl(또는 pool 1 개).
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common92 as K  # noqa: E402
import fastsw as FS  # noqa: E402
import tune92 as T  # noqa: E402
from common92 import E, SL, TS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--theta", type=float, required=True)
    ap.add_argument("--bag", type=int, default=5)
    ap.add_argument("--out", required=True)
    ap.add_argument("--held", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    cfg = T.VARIANTS[a.variant]; gs = cfg["groups"]
    kw = dict(max_iter=cfg["max_iter"], lr=cfg["lr"], leaves=cfg["leaves"])
    ec_model, lam = K.ec_model_lam()
    seeds = [0, 1, 2]
    models = {}
    path = os.path.join(a.out, "models.pkl")
    if os.path.exists(path):
        models = pickle.load(open(path, "rb"))
    else:
        rows = {}
        for s in seeds:
            rule = TS.rule_of(s)
            d, EC, risk, p, pen = TS.load_seed(s, "ext", ec_model)
            base = FS.sequential(d, risk, p, None, rule, pen, lam, pos=FS.positions(d))
            tr = np.arange(len(base))
            pca = SL.fit_pca(d["feat"]) if "feat" in gs else None
            P = FS.prep(d, p, pca)
            if "stack" in gs:
                st, hs = FS.stack_table(d, p, P, tr, np.array([], int), d["log"])
                P["stack"] = st
            else:
                hs = None
            X, y, g = FS.train_rows(d, p, P, base, pen, EC, tr, gs)
            rows[s] = (X, y, d["log"][g], pca, hs)
            print(f"[s{s}] 학습 행 {len(y)} ({time.time() - t0:.0f}s)", flush=True)
            del d, EC
        if cfg["pool"]:
            X = np.concatenate([rows[s][0] for s in seeds]); y = np.concatenate([rows[s][1] for s in seeds]); gl = np.concatenate([rows[s][2] for s in seeds])
            m = SL.fit_bag(X, y, gl, B=a.bag, **kw)
            for s in seeds:
                models[s] = dict(model=m, pca=rows[s][3], heads=rows[s][4])
        else:
            for s in seeds:
                X, y, gl, pca, hs = rows[s]
                models[s] = dict(model=SL.fit_bag(X, y, gl, B=a.bag, **kw), pca=pca, heads=hs)
        for s in seeds:
            models[s].update(variant=a.variant, theta=a.theta, groups=list(gs), trained_on="navtrain tune ext 전체" + (" (3 시드 행 묶음)" if cfg["pool"] else ""))
        pickle.dump(models, open(path, "wb"))
        print(f"학습 끝 ({time.time() - t0:.0f}s)", flush=True)
    if not a.held:
        return
    rep = dict(variant=a.variant, theta=a.theta, seeds={}, time=time.strftime("%F %T"))
    EB, EN, toks = [], [], None
    for s in seeds:
        sw = pickle.load(open(os.path.join(K.FINAL, f"switch_s{s}.pkl"), "rb"))
        rule = TS.rule_of(s)
        d, EC, risk, p, pen = K.load_held(s, ec_model)
        _, cur, _, _, _ = K.final_pick(d, risk, p, pen, rule, lam, sw)
        mm = models[s]
        P = FS.prep(d, p, mm["pca"])
        if "stack" in gs:
            P["stack"] = FS.pred_heads(mm["heads"], d, p, P, np.arange(len(d["prev"])))
        new = FS.sequential(d, risk, p, P, rule, pen, lam, mm["model"], a.theta, gs, "riskcap")
        co, ce, _ = E.evaluate(d, cur, EC)
        no, ne, _ = E.evaluate(d, new, EC)
        hp = d["prev"] >= 0
        rep["seeds"][f"s{s}"] = dict(cur=co, new=no, delta={k: no[k] - co[k] for k in co if isinstance(co[k], float)}, boot=E.cluster_boot(ce, ne, d["log"]),
                                     diff_vs_cur=float((new != cur).mean()), delta_with_prev=float((ne - ce)[hp].mean() * 100), delta_no_prev=float((ne - ce)[~hp].mean() * 100))
        if toks is not None:
            assert np.array_equal(toks, d["tokens"])
        toks = d["tokens"]; EB.append(ce); EN.append(ne); lg = d["log"]; hp0 = hp
        print(f"[held s{s}] 현재 {co['epdms']:.3f} → {no['epdms']:.3f} Δ {no['epdms'] - co['epdms']:+.3f} {rep['seeds'][f's{s}']['boot']['ci']} ({time.time() - t0:.0f}s)", flush=True)
    b, n = np.mean(EB, 0), np.mean(EN, 0)
    rep["seed_mean"] = dict(cur=float(b.mean() * 100), new=float(n.mean() * 100), boot=E.cluster_boot(b, n, lg),
                            delta_with_prev=float((n - b)[hp0].mean() * 100), delta_no_prev=float((n - b)[~hp0].mean() * 100))
    rep["seed_mean"]["navtest_projection_ratio0.9"] = 90.60 + 0.9 * rep["seed_mean"]["boot"]["mean"]
    json.dump(rep, open(os.path.join(a.out, "held_eval.json"), "w"), indent=1, ensure_ascii=False)
    print("[3 시드 평균 held]", json.dumps(rep["seed_mean"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
