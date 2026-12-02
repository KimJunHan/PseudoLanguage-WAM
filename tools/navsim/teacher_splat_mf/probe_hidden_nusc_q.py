# 신규(2026-12-01): §7.2 — nuScenes 질의 대조 재탐침(사전 등록 문서 §7.2). probe_hidden_nusc.py 와 같은 절차에 학생 계획 질의 PCA 32(학습 겹 적합)를 Q0 에 넣음.
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import probe_hidden_nusc as P  # noqa: E402

W = P.W
QD = os.path.join(W, "nusc_planq_s{}")


def main():
    from sklearn.ensemble import HistGradientBoostingRegressor
    H = np.load(os.path.join(W, "hid_nusc_train.npz")); pos = {t: i for i, t in enumerate(H["tokens"])}
    TP = P.pca_fit(H["X"].astype(np.float64), 32)(H["X"].astype(np.float64))
    res = dict(seeds={}, rule="mean pickL2(QT)−pickL2(Q0) ≤ −0.010 & 세 시드 < 0, 그리고 QT−QS 같은 기준 (Q0 = 학생 특징 + 계획 질의)")
    for s in range(3):
        z = np.load(os.path.join(W, f"nusc_s{s}.npz")); q = np.load(os.path.join(QD.format(s), "planq.npz"))
        assert not bool(q["smoke"])
        qi = {t: k for k, t in enumerate(q["tokens"])}
        j = np.array([qi[t] for t in z["tokens"]])
        dc = float(np.abs(q["cls"][j] - z["cls"]).max()); dr = float(np.abs(q["reg"][j] - z["reg"]).max())
        if dc > 1e-4 or dr > 1e-4:
            raise RuntimeError(f"s{s}: 질의 기록과 탐침 자료 불일치 {dc} {dr}")
        F16 = q["feat16"][j].astype(np.float64)
        n = len(z["tokens"]); ar = np.arange(n)
        own = np.array([pos[t] for t in z["tokens"]]); shf = P.shuffle_rows(z["scene"], own)
        reg = z["reg"].reshape(n, 16, 12); cls = z["cls"]; l2 = z["L2"].mean(-1); y = l2 - l2.mean(1, keepdims=True)
        rank = np.argsort(np.argsort(-cls, 1), 1); top = reg[ar, cls.argmax(1)]
        X0 = np.concatenate([reg, reg - reg.mean(1, keepdims=True), cls[..., None], rank[..., None],
                             np.linalg.norm((reg - top[:, None]).reshape(n, 16, 6, 2), axis=-1), z["PS"][..., None]], -1)
        T = np.repeat(TP[own][:, None], 16, 1); S = np.repeat(TP[shf][:, None], 16, 1)
        fold = np.array([P.fold_of(c) for c in z["scene"]])
        pr = {a: np.zeros((n, 16)) for a in ("Q0", "QT", "QS", "N0", "NT")}
        for k in range(2):
            tr, te = fold != k, fold == k
            Q = P.pca_fit(F16[tr].reshape(-1, 256), 32)(F16.reshape(-1, 256)).reshape(n, 16, 32)
            feats = dict(Q0=[X0, Q], QT=[X0, Q, T], QS=[X0, Q, S], N0=[X0], NT=[X0, T])
            for a, parts in feats.items():
                X = np.concatenate(parts, -1)
                r = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=63, l2_regularization=1.0, random_state=0)
                r.fit(X[tr].reshape(-1, X.shape[-1]), y[tr].reshape(-1))
                pr[a][te] = r.predict(X[te].reshape(-1, X.shape[-1])).reshape(-1, 16)
        col = z["COL"].max(-1) > 0
        R = {a: dict(pickL2=float(l2[ar, v.argmin(1)].mean()), col=float(col[ar, v.argmin(1)].mean() * 100)) for a, v in pr.items()}
        R["cls_top1"] = dict(pickL2=float(l2[ar, cls.argmax(1)].mean()), col=float(col[ar, cls.argmax(1)].mean() * 100))
        R["maxdiff"] = [dc, dr]
        res["seeds"][f"s{s}"] = R
        print(f"[s{s}] {json.dumps(R)}", flush=True)
    g = lambda a: np.array([res["seeds"][f"s{s}"][a]["pickL2"] for s in range(3)])
    d0, ds = g("QT") - g("Q0"), g("QT") - g("QS")
    ok = d0.mean() <= -0.010 and (d0 < 0).all() and ds.mean() <= -0.010 and (ds < 0).all()
    res.update(d_QT_Q0=d0.tolist(), d_QT_QS=ds.tolist(), pass_H_NUS_Q=bool(ok))
    print(f"QT−Q0 {d0.mean():+.4f} {d0.round(4)} | QT−QS {ds.mean():+.4f} {ds.round(4)} → {'PASS' if ok else 'FAIL'}")
    json.dump(res, open(os.path.join(W, "probe_hidden_nusc_q.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
