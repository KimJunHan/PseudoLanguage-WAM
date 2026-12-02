# 신규(2026-12-01): G1b — ctrl ∪ MeanFlow 후보 합집합 + 교체 판정기(학습 없는 생성, CPU). 규칙은 문서 §9.2 에 결과 전에 고정.
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "epdms92"))
sys.path.insert(0, HERE)
from common92 import SL  # noqa: E402
from probe_hidden_navsim import pca_fit  # noqa: E402

R = "results/meanflow_20261130/dump"
W = "results/teacher_splat_mf_20261201"
THS = [0.0, 0.01, 0.02]


def kin(poses, v0):
    xy = np.concatenate([np.zeros(poses.shape[:-2] + (1, 2)), poses[..., :2]], -2)
    v = np.linalg.norm(np.diff(xy, axis=-2), axis=-1) / 0.5               # (...,8)
    a = np.diff(np.concatenate([v0[:, None, None] * np.ones(v.shape[:-1] + (1,)), v], -1), axis=-1) / 0.5
    j = np.diff(a, axis=-1) / 0.5
    return np.stack([np.abs(v[..., 0] - v0[:, None]), np.abs(a[..., 1]), np.abs(a).max(-1), np.abs(j).max(-1)], -1)


def shuffle_rows(logs, own, seed=0):
    u = np.unique(logs); order = np.random.default_rng(seed).permutation(len(u))
    tgt = {u[order[k]]: u[order[(k + 1) % len(u)]] for k in range(len(u))}
    rows = {c: np.where(logs == c)[0] for c in u}
    out = np.empty(len(logs), int)
    for c in u:
        src, dst = rows[c], rows[tgt[c]]
        out[src] = own[dst[np.arange(len(src)) % len(dst)]]
    return out


def main():
    from sklearn.ensemble import HistGradientBoostingRegressor
    H = np.load(os.path.join(W, "hid_navsim_tune.npz")); hpos = {t: i for i, t in enumerate(H["tokens"])}
    TP = pca_fit(H["X"].astype(np.float64), 32)(H["X"].astype(np.float64))
    res = dict(seeds={})
    for s in (0, 1, 2):
        A = {k: np.load(f"{R}/{k}_s{s}/modes.npz") for k in ("ctrl", "mf")}
        Z = {k: np.load(f"{R}/{k}_s{s}/score/scores.npz") for k in ("ctrl", "mf")}
        assert (A["ctrl"]["tokens"] == A["mf"]["tokens"]).all() and (Z["ctrl"]["tokens"] == A["ctrl"]["tokens"]).all()
        tok = A["ctrl"]["tokens"].astype(str); n = len(tok); ar = np.arange(n)
        logs = Z["ctrl"]["log_name"].astype(str); ego = Z["ctrl"]["ego"]; v0 = np.hypot(ego[:, 3], ego[:, 4])
        P = np.concatenate([A["ctrl"]["poses16"], A["mf"]["poses16"]], 1)          # (n,32,8,3)
        EP = np.concatenate([Z["ctrl"]["epdms"], Z["mf"]["epdms"]], 1)
        VETO = np.concatenate([A["ctrl"]["veto16"], A["mf"]["veto16"]], 1)
        RAW = np.concatenate([A["ctrl"]["raw16"], A["mf"]["raw16"]], 1); RES = np.concatenate([A["ctrl"]["resc16"], A["mf"]["resc16"]], 1)
        SRC = np.repeat(np.r_[np.zeros(16), np.ones(16)][None], n, 0)
        c = A["ctrl"]["sel"]
        K = kin(P, v0)                                                              # (n,32,4)
        pc = P[ar, c]                                                               # (n,8,3)
        ade = np.linalg.norm(P[..., :2] - pc[:, None, :, :2], axis=-1).mean(-1); dend = P[:, :, -1, :2] - pc[:, None, -1, :2]
        pair = np.concatenate([P[:, 16:], P[:, :16]], 1)
        pend = np.linalg.norm(P[:, :, -1, :2] - pair[:, :, -1, :2], axis=-1)
        rk = np.argsort(np.argsort(-RES, 1), 1)
        rep = lambda v: np.repeat(v[:, None], 32, 1)
        Xb = np.concatenate([SRC[..., None], RAW[..., None], RES[..., None], VETO[..., None].astype(float), rk[..., None],
                             P[..., :2].reshape(n, 32, 16), ade[..., None], dend, pend[..., None], K,
                             rep(ego[:, 3:7]), rep(np.eye(3)[A["ctrl"]["cmd"]]),
                             rep(np.concatenate([RAW[ar, c][:, None], RES[ar, c][:, None], K[ar, c], pc[:, :, :2].reshape(n, 16)], -1))], -1)
        own = np.array([hpos[t] for t in tok]); shf = shuffle_rows(logs, own)
        TT = np.repeat(TP[own][:, None], 32, 1); TS_ = np.repeat(TP[shf][:, None], 32, 1)
        y = EP - EP[ar, c][:, None]
        fold = np.array([SL.fold_of(lg, 2) for lg in logs])
        arms = dict(J_ctrl=(Xb, 16), J_U=(Xb, 32), J_UT=(np.concatenate([Xb, TT], -1), 32), J_US=(np.concatenate([Xb, TS_], -1), 32))
        R_ = dict(top1_ctrl=float(EP[ar, c].mean() * 100), top1_mf=float(Z["mf"]["epdms"][ar, A["mf"]["sel"]].mean() * 100),
                  oracle_nv_ctrl=float(np.where(VETO[:, :16], -np.inf, EP[:, :16]).max(1).clip(0).mean() * 100),
                  oracle_nv_U=float(np.where(VETO, -np.inf, EP).max(1).clip(0).mean() * 100))
        for a, (X, Kc) in arms.items():
            pred = np.full((n, 32), -np.inf)
            elig = (~VETO) & (np.arange(32)[None] < Kc) & (np.arange(32)[None] != c[:, None])
            for k in range(2):
                tr, te = fold != k, fold == k
                m_tr = tr[:, None] & elig
                mdl = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=63, l2_regularization=1.0, random_state=0)
                mdl.fit(X[m_tr], y[m_tr])
                pt = mdl.predict(X[te].reshape(-1, X.shape[-1])).reshape(-1, 32)
                pred[te] = np.where(elig[te], pt, -np.inf)
            best = pred.argmax(1); bv = pred[ar, best]
            for th in THS:
                pk = np.where(bv > th, best, c)
                R_[f"{a}|{th}"] = dict(pick=float(EP[ar, pk].mean() * 100), switch=float((pk != c).mean()), to_mf=float((pk >= 16).mean()))
        res["seeds"][f"s{s}"] = R_
        print(f"[s{s}] " + json.dumps({k: (v if not isinstance(v, dict) else round(v['pick'], 3)) for k, v in R_.items()}), flush=True)
    g = lambda key: np.array([res["seeds"][f"s{s}"][key]["pick"] for s in range(3)])
    th = max(THS, key=lambda t: g(f"J_U|{t}").mean())
    U, C0 = g(f"J_U|{th}"), g(f"J_ctrl|{th}")
    top1 = np.array([res["seeds"][f"s{s}"]["top1_ctrl"] for s in range(3)])
    dMF = U - C0; dTop = U - top1
    passMF = dMF.mean() >= 0.30 and (dMF > 0).all() and (dTop >= -0.10).all()
    dT0, dTS = g(f"J_UT|{th}") - U, g(f"J_UT|{th}") - g(f"J_US|{th}")
    passT = passMF and dT0.mean() >= 0.15 and (dT0 > 0).all() and dTS.mean() >= 0.15 and (dTS > 0).all()
    res.update(theta=th, d_U_ctrljudge=dMF.tolist(), d_U_top1=dTop.tolist(), d_UT_U=dT0.tolist(), d_UT_US=dTS.tolist(),
               pass_G1b_MF=bool(passMF), pass_G1b_T=bool(passT))
    print(f"θ* {th} | J_U − J_ctrl {dMF.mean():+.3f} {dMF.round(3)} | J_U − top1 {dTop.round(3)} → G1b-MF {'PASS' if passMF else 'FAIL'}")
    print(f"J_UT − J_U {dT0.mean():+.3f} {dT0.round(3)} | J_UT − J_US {dTS.mean():+.3f} {dTS.round(3)} → G1b-T {'PASS' if passT else 'FAIL'}")
    json.dump(res, open(os.path.join(W, "g1b_union.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
