# 신규(2026-12-01): §7(b) 사후 진단(판정에 안 씀) — L2 회귀로 고른 모드의 충돌률(cls top1·Q0·QT·QS), 장면 부트스트랩 95 %.
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import probe_hidden_nusc as P  # noqa: E402

W = P.W
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402
H = np.load(os.path.join(W, "hid_nusc_train.npz")); pos = {t: i for i, t in enumerate(H["tokens"])}
TP = P.pca_fit(H["X"].astype(np.float64), 32)(H["X"].astype(np.float64))
for s in range(3):
    z = np.load(os.path.join(W, f"nusc_s{s}.npz")); n = len(z["tokens"]); ar = np.arange(n)
    own = np.array([pos[t] for t in z["tokens"]]); shf = P.shuffle_rows(z["scene"], own)
    reg = z["reg"].reshape(n, 16, 12); cls = z["cls"]; l2 = z["L2"].mean(-1); y = l2 - l2.mean(1, keepdims=True); col = z["COL"].max(-1) > 0
    rank = np.argsort(np.argsort(-cls, 1), 1); top = reg[ar, cls.argmax(1)]
    X0 = np.concatenate([reg, reg - reg.mean(1, keepdims=True), cls[..., None], rank[..., None],
                         np.linalg.norm((reg - top[:, None]).reshape(n, 16, 6, 2), axis=-1), z["PS"][..., None]], -1)
    feats = dict(Q0=X0, QT=np.concatenate([X0, np.repeat(TP[own][:, None], 16, 1)], -1), QS=np.concatenate([X0, np.repeat(TP[shf][:, None], 16, 1)], -1))
    fold = np.array([P.fold_of(c) for c in z["scene"]]); pk = {}
    for a, X in feats.items():
        pr = np.zeros((n, 16))
        for k in range(2):
            tr, te = fold != k, fold == k
            r = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=63, l2_regularization=1.0, random_state=0)
            r.fit(X[tr].reshape(-1, X.shape[-1]), y[tr].reshape(-1)); pr[te] = r.predict(X[te].reshape(-1, X.shape[-1])).reshape(-1, 16)
        pk[a] = pr.argmin(1)
    pk["cls"] = cls.argmax(1)
    sc = np.unique(z["scene"], return_inverse=True)[1]
    rng = np.random.default_rng(0); B = rng.integers(0, sc.max() + 1, size=(1000, sc.max() + 1))
    d = (l2[ar, pk["QT"]] - l2[ar, pk["Q0"]])
    sm = np.bincount(sc, weights=d); cn = np.bincount(sc)
    ci = np.percentile(sm[B].sum(1) / cn[B].sum(1), [2.5, 97.5])
    print(f"s{s} " + " ".join(f"{a}: L2 {l2[ar, v].mean():.4f} col {col[ar, v].mean() * 100:.3f}%" for a, v in pk.items()) + f" | ΔL2(QT−Q0) 95% {ci.round(4)}", flush=True)
