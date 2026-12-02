# 신규(2026-11-23): navtest EPDMS ≥ 90 작업 — 교체 판정기 설정 고르기(navtrain tune 분할, 로그 K 겹 교차 적합, 인과 순차 평가). 기존 소스 무수정.
"""tune 분할에서만: 로그 해시 K 겹으로 나눠 (K−1) 겹으로 판정기를 학습하고 나머지 겹을 인과 순차로 선택·채점한다(교차 적합).
격자: 특징 묶음 × 교체 제한(없음 / 위험 상한) × θ. 기준(교체 없음) 대비 ΔEPDMS 를 시드별로 내고, 시드 평균 최대 설정을 고른다.
held 는 읽지 않는다. 산출: --out/tune_grid.json, chosen.json.
사용: $NAVSIM_PY tools/navsim/epdms90/tune_switch.py --seeds 0 --out results/navsim_epdms90_20261123/tune_v1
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
import switch_lib as SL  # noqa: E402
from switch_lib import E  # noqa: E402

THETAS = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.07, 0.1, 0.15]
ECROOT = "results/navsim_ec_consistency_20261123"
W = "results/navsim_epdms90_20261123"
HEADS = {0: "results/navsim_safety_scorer_safe_20261117", 1: "results/navsim_safety_scorer_safe_s1_20261117", 2: "results/navsim_safety_scorer_safe_s2_20261118"}


def rule_of(seed):
    hd = HEADS[seed]
    f = os.path.join(hd, "rule_chosen.json")
    if not os.path.exists(f):
        f = os.path.join(hd, "rule_applied.json")
    r = json.load(open(f))
    assert r["rule"] == "A"
    return r


def tune_dirs(seed, which):
    if seed == 0:
        base = [os.path.join(ECROOT, "tune_s0")]
        return base if which == "old" else base + [os.path.join(W, "dump", "s0_tunenew_a"), os.path.join(W, "dump", "s0_tunenew_b")]
    return [os.path.join(W, "dump", f"s{seed}_tune_a"), os.path.join(W, "dump", f"s{seed}_tune_b")]


def load_seed(seed, which, ec_model):
    chains = os.path.join(ECROOT, "chains.npz") if which == "old" else os.path.join(W, "chains_ext.npz")
    ego = os.path.join(ECROOT, "ego_infos_chains.npz") if which == "old" else os.path.join(W, "ego_infos_ext.npz")
    d = SL.load_multi(tune_dirs(seed, which), chains, "tune", ego)
    EC = SL.ec_tables(d, os.path.join(W, "tables", f"ec_tune_{which}_s{seed}.npz"))
    risk, p = E.safety_risk(d, os.path.join(HEADS[seed], "heads_x", "heads.pt"))
    F = SL.kin_all(d)
    pen = SL.ec_pen_table(ec_model, F)
    return d, EC, risk, p, pen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--which", default="old", choices=["old", "ext"])
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--groups", nargs="+", default=["all", "nofeat", "noecpen"])
    ap.add_argument("--restrict", nargs="+", default=["none", "riskcap"])
    ap.add_argument("--bag", type=int, default=1, help="로그 부트스트랩 GBDT 개수(1 이면 단일)")
    ap.add_argument("--max-iter", type=int, default=400)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--leaves", type=int, default=31)
    ap.add_argument("--thetas", type=float, nargs="+", default=THETAS)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(os.path.join(W, "tables"), exist_ok=True)
    t0 = time.time()
    ecsel = json.load(open(os.path.join(ECROOT, "select_s0", "chosen.json")))
    ec_model = pickle.load(open(os.path.join(ECROOT, "select_s0", "learned_head.pkl"), "rb"))["model"]   # 이 프로젝트가 만든 파일(신뢰 출처)
    lam = ecsel["lam"]
    gsets = dict(all=SL.GROUPS, nofeat=tuple(g for g in SL.GROUPS if g != "feat"), noecpen=tuple(g for g in SL.GROUPS if g != "ecpen"),
                 minimal=("risk", "score", "len"))
    grid = {}
    for seed in a.seeds:
        rule = rule_of(seed)
        d, EC, risk, p, pen = load_seed(seed, a.which, ec_model)
        base = SL.run_sequential(d, risk, p, rule, pen, lam)
        if seed == 0 and a.which == "old":   # 기존 EC 선택 결과와 같은지(ec_lib.sequential_select)
            ref = E.sequential_select(d, risk, rule, lambda i, j: pen[i, j], lam, "A_then_pen")
            assert np.array_equal(base, ref), "교체 없는 순차 선택이 EC 선택과 다르다"
        bo, be, _ = E.evaluate(d, base, EC)
        print(f"[s{seed}] token {len(base)} 로그 {len(np.unique(d['log']))} 기준 EPDMS {bo['epdms']:.3f} ({time.time() - t0:.0f}s)", flush=True)
        fold = np.array([SL.fold_of(lg, a.k) for lg in d["log"]])
        preds = {}
        checked = False
        for gname in a.groups:
            gs = gsets[gname]
            models = []
            for k in range(a.k):
                tr = np.where(fold != k)[0]
                pca = SL.fit_pca(d["feat"][tr])
                X, y, ri = SL.train_matrix(d, p, base, pen, EC, pca, gs, rows=tr, return_rows=True)
                kw = dict(max_iter=a.max_iter, lr=a.lr, leaves=a.leaves)
                mdl = SL.fit_bag(X, y, d["log"][ri], B=a.bag, **kw) if a.bag > 1 else SL.fit_switch(X, y, **kw)
                models.append((mdl, pca))
            subs, tabs = [], []
            for k in range(a.k):
                # 겹 k token 만 그 겹 모델로(사슬은 로그 안에 있으므로 겹을 넘지 않는다)
                te = fold == k
                sub = {kk: (v[te] if isinstance(v, np.ndarray) and len(v) == len(base) else v) for kk, v in d.items()}
                remap = -np.ones(len(base), int); remap[np.where(te)[0]] = np.arange(te.sum())
                sub["prev"] = np.where(d["prev"][te] >= 0, remap[np.maximum(d["prev"][te], 0)], -1)
                assert (sub["prev"][d["prev"][te] >= 0] >= 0).all()
                Cij, Gij = SL.precompute(sub, risk[te], p[te], rule, pen[te], lam, models[k][0], models[k][1], gs)
                if not checked:   # 빠른 경로 = 원래 순차 경로(앞 300 token, θ 0.03, 두 제한) 단언
                    m3 = 300
                    s3 = {kk: (v[:m3] if isinstance(v, np.ndarray) and len(v) == te.sum() else v) for kk, v in sub.items()}
                    for rs_ in ("none", "riskcap"):
                        r_ = None if rs_ == "none" else rs_
                        f_ = SL.fast_sequential(s3, risk[te][:m3], rule, Cij[:m3], Gij[:m3], 0.03, r_)
                        o_ = SL.run_sequential(s3, risk[te][:m3], p[te][:m3], rule, pen[te][:m3], lam, models[k][0], 0.03, models[k][1], gs, r_)
                        assert np.array_equal(f_, o_), "빠른 경로가 순차 경로와 다르다"
                    checked = True
                subs.append((te, sub)); tabs.append((Cij, Gij))
            for rs in a.restrict:
                for th in a.thetas:
                    pick = base.copy()
                    for k in range(a.k):
                        te, sub = subs[k]
                        pick[te] = SL.fast_sequential(sub, risk[te], rule, tabs[k][0], tabs[k][1], th, None if rs == "none" else rs)
                    o, e, _ = E.evaluate(d, pick, EC)
                    key = f"{gname}|{rs}|{th}"
                    bt = E.cluster_boot(be, e, d["log"], n=2000)
                    rec = dict(d_epdms=o["epdms"] - bo["epdms"], ci=bt["ci"], switch=float((pick != base).mean() * 100),
                               **{f"d_{s}": o[s] - bo[s] for s in ("nc", "dac", "ddc", "tlc", "ep", "ttc", "lk", "hc", "ec")})
                    grid.setdefault(key, {})[f"s{seed}"] = rec
                    print(f"[s{seed}] {key:28s} ΔEPDMS {rec['d_epdms']:+.3f} [{bt['ci'][0]:+.3f},{bt['ci'][1]:+.3f}] 교체 {rec['switch']:.1f}% "
                          f"ΔNC {rec['d_nc']:+.2f} ΔDAC {rec['d_dac']:+.2f} ΔTLC {rec['d_tlc']:+.2f} ΔEP {rec['d_ep']:+.2f} ΔTTC {rec['d_ttc']:+.2f} "
                          f"ΔEC {rec['d_ec']:+.2f} ({time.time() - t0:.0f}s)", flush=True)
        grid[f"base_s{seed}"] = bo
    json.dump(grid, open(os.path.join(a.out, "tune_grid.json"), "w"), indent=1, ensure_ascii=False)
    keys = [k for k in grid if not k.startswith("base")]
    best = max(keys, key=lambda k: np.mean([v["d_epdms"] for v in grid[k].values()]))
    print("[최선]", best, grid[best], flush=True)


if __name__ == "__main__":
    main()
