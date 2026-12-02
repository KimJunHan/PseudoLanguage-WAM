# 신규(2026-12-01): §7(a) — 교사 캐시 은닉 상태가 학생 특징(계획 질의 포함)으로 설명 안 되는 후보 EPDMS 를 예측하는가(사전 등록 규칙, 문서 §7.0).
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "epdms91"))
sys.path.insert(0, os.path.join(HERE, "..", "epdms92"))
sys.path.insert(0, os.path.join(HERE, "..", "epdms92_lang"))
import tune_ag as TA  # noqa: E402  (attach_ag, 원본 무수정)
import stage2_lib as S2  # noqa: E402
import common92 as K  # noqa: E402
import langfeat as LF  # noqa: E402
from common92 import SL  # noqa: E402

W = "results/teacher_splat_mf_20261201"
ARMS = ["Q0", "QT", "QS", "N0", "NT"]


def pca_fit(X, k, seed=0):
    mu = X.mean(0); sd = X.std(0) + 1e-6
    Z = (X - mu) / sd
    rng = np.random.default_rng(seed)
    sub = Z[rng.choice(len(Z), min(len(Z), 20000), replace=False)]
    _, _, Vt = np.linalg.svd(sub - sub.mean(0), full_matrices=False)
    return lambda Y: ((Y - mu) / sd) @ Vt[:k].T


def main():
    from sklearn.ensemble import HistGradientBoostingRegressor
    t0 = time.time()
    ec_model, lam = K.ec_model_lam()
    H = np.load(os.path.join(W, "hid_navsim_tune.npz"))
    hid_tok = H["tokens"]; proj = pca_fit(H["X"].astype(np.float64), 32)
    TP = proj(H["X"].astype(np.float64))                               # (nh,32)
    res = dict(seeds={}, rule="mean pick(QT)−pick(Q0) ≥ +0.15 & 세 시드 > 0, pick(QT)−pick(QS) ≥ +0.15 & 세 시드 > 0, 세 시드 mse(QT) < mse(Q0)")
    for s in (0, 1, 2):
        d, EC, risk, p, pen, rule = S2.load("cur", s, "tune", ec_model)
        TA.attach_ag(d, s)
        n = len(d["tokens"]); ar = np.arange(n)
        A = dict(tokens=hid_tok)
        own = LF.own_index(d, A); shf = LF.shuffle_index(d, A)
        assert (hid_tok[own] == d["tokens"]).all() and (hid_tok[shf] != d["tokens"]).all()
        ep = d["epdms"]; nv = ~d["veto"]
        mean_nv = np.where(nv, ep, 0).sum(1) / np.maximum(nv.sum(1), 1)
        y = ep - mean_nv[:, None]
        tr = d["traj"].astype(np.float64)
        rep = lambda v: np.repeat(v[:, None], 16, 1)
        base = [tr, tr - tr.mean(1, keepdims=True), d["raw"][..., None], d["resc"][..., None],
                (d["resc"] - d["resc"].max(1, keepdims=True))[..., None], d["L"][..., None], p, risk[..., None], d["af"], d["mf"],
                rep(d["ego"][:, 3:7]), rep(np.eye(3)[d["cmd"]])]
        X0n = np.concatenate([b.astype(np.float64) for b in base], -1)    # 질의 없음
        fold = np.array([SL.fold_of(lg, 2) for lg in d["log"]])
        F16 = d["feat"].astype(np.float32)
        oof = {a: np.full((n, 16), np.nan) for a in ARMS}
        for k in range(2):
            trn, te = fold != k, fold == k
            fp = pca_fit(F16[trn].reshape(-1, 256).astype(np.float64), 32)
            Q = fp(F16.reshape(-1, 256).astype(np.float64)).reshape(n, 16, 32)
            TT = rep(TP[own]).reshape(n, 16, 32) if False else np.repeat(TP[own][:, None], 16, 1)
            TS_ = np.repeat(TP[shf][:, None], 16, 1)
            feats = dict(Q0=[X0n, Q], QT=[X0n, Q, TT], QS=[X0n, Q, TS_], N0=[X0n], NT=[X0n, TT])
            for a in ARMS:
                X = np.concatenate(feats[a], -1)
                m_tr = trn[:, None] & nv
                mdl = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=63, l2_regularization=1.0, random_state=0)
                mdl.fit(X[m_tr], y[m_tr])
                oof[a][te] = mdl.predict(X[te].reshape(-1, X.shape[-1])).reshape(-1, 16)
                print(f"[s{s}] 겹 {k} {a} ({time.time() - t0:.0f}s)", flush=True)
        R = {}
        for a in ARMS:
            g = np.where(nv, oof[a], -np.inf); pk = g.argmax(1)
            pk = np.where(nv.any(1), pk, d["sel"])
            R[a] = dict(pick=float(ep[ar, pk].mean() * 100), mse=float(((oof[a] - y)[nv] ** 2).mean() * 1e4))
        R["ref_top1"] = float(ep[ar, d["sel"]].mean() * 100)
        R["oracle_nv"] = float(np.where(nv, ep, -np.inf).max(1).clip(min=0).mean() * 100)
        res["seeds"][f"s{s}"] = R
        print(f"[s{s}] " + json.dumps(R), flush=True)
    dq = [res["seeds"][f"s{s}"]["QT"]["pick"] - res["seeds"][f"s{s}"]["Q0"]["pick"] for s in range(3)]
    ds = [res["seeds"][f"s{s}"]["QT"]["pick"] - res["seeds"][f"s{s}"]["QS"]["pick"] for s in range(3)]
    dm = [res["seeds"][f"s{s}"]["QT"]["mse"] < res["seeds"][f"s{s}"]["Q0"]["mse"] for s in range(3)]
    ok = np.mean(dq) >= 0.15 and all(x > 0 for x in dq) and np.mean(ds) >= 0.15 and all(x > 0 for x in ds) and all(dm)
    res.update(d_QT_Q0=dq, d_QT_QS=ds, mse_better=dm, pass_H_NAV=bool(ok))
    print(f"QT−Q0 {np.mean(dq):+.3f} {dq} | QT−QS {np.mean(ds):+.3f} {ds} | mse {dm} → {'PASS' if ok else 'FAIL'}")
    json.dump(res, open(os.path.join(W, "probe_hidden_navsim.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
