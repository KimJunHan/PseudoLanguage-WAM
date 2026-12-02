# 신규(2026-12-01): §7(b) — nuScenes train 부분집합: 교사 캐시 은닉 상태가 모드 L2·충돌 잔차를 예측하는가(사전 등록 규칙, 문서 §7.0).
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from probe_hidden_navsim import pca_fit  # noqa: E402

W = "results/teacher_splat_mf_20261201"


def fold_of(key, salt=""):
    import hashlib
    return int(hashlib.md5((salt + key).encode()).hexdigest(), 16) % 2


def shuffle_rows(scene, own, seed=0):
    """장면 단위 고정점 없는 순열: 표본 i → 다른 장면의 (장면 안 위치 mod 길이) 표본 행."""
    sc = np.unique(scene); order = np.random.default_rng(seed).permutation(len(sc))
    tgt = {sc[order[k]]: sc[order[(k + 1) % len(sc)]] for k in range(len(sc))}
    rows = {c: np.where(scene == c)[0] for c in sc}
    out = np.empty(len(scene), int)
    for c in sc:
        src, dst = rows[c], rows[tgt[c]]
        out[src] = own[dst[np.arange(len(src)) % len(dst)]]
    return out


def auroc(s, y):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s))


def main():
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    H = np.load(os.path.join(W, "hid_nusc_train.npz"))
    pos = {t: i for i, t in enumerate(H["tokens"])}
    TP = pca_fit(H["X"].astype(np.float64), 32)(H["X"].astype(np.float64))
    res = dict(seeds={})
    for s in range(3):
        z = np.load(os.path.join(W, f"nusc_s{s}.npz"))
        n = len(z["tokens"]); ar = np.arange(n)
        own = np.array([pos[t] for t in z["tokens"]]); shf = shuffle_rows(z["scene"], own)
        reg = z["reg"].reshape(n, 16, 12); cls = z["cls"]
        l2 = z["L2"].mean(-1); y_l2 = l2 - l2.mean(1, keepdims=True); col = (z["COL"].max(-1) > 0).astype(int)
        rank = np.argsort(np.argsort(-cls, 1), 1)
        top = reg[ar, cls.argmax(1)]
        X0 = np.concatenate([reg, reg - reg.mean(1, keepdims=True), cls[..., None], rank[..., None],
                             np.linalg.norm((reg - top[:, None]).reshape(n, 16, 6, 2), axis=-1), z["PS"][..., None]], -1)
        T = np.repeat(TP[own][:, None], 16, 1); S = np.repeat(TP[shf][:, None], 16, 1)
        feats = dict(Q0=X0, QT=np.concatenate([X0, T], -1), QS=np.concatenate([X0, S], -1))
        fold = np.array([fold_of(c) for c in z["scene"]])
        pl, pc = {a: np.zeros((n, 16)) for a in feats}, {a: np.zeros((n, 16)) for a in feats}
        for k in range(2):
            tr, te = fold != k, fold == k
            for a, X in feats.items():
                F = X.shape[-1]
                r = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=63, l2_regularization=1.0, random_state=0)
                r.fit(X[tr].reshape(-1, F), y_l2[tr].reshape(-1))
                pl[a][te] = r.predict(X[te].reshape(-1, F)).reshape(-1, 16)
                c = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=63, l2_regularization=1.0, random_state=0)
                c.fit(X[tr].reshape(-1, F), col[tr].reshape(-1))
                pc[a][te] = c.predict_proba(X[te].reshape(-1, F))[:, 1].reshape(-1, 16)
        R = {a: dict(pickL2=float(l2[ar, pl[a].argmin(1)].mean()), colAUC=auroc(pc[a].reshape(-1), col.reshape(-1))) for a in feats}
        R["cls_top1_L2"] = float(l2[ar, cls.argmax(1)].mean()); R["n"] = int(n); R["pos_rate"] = float(col.mean())
        R["counts"] = json.loads(str(z["counts"]))
        res["seeds"][f"s{s}"] = R
        print(f"[s{s}] {json.dumps(R)}", flush=True)
    g = lambda a, m: np.array([res["seeds"][f"s{s}"][a][m] for s in range(3)])
    dl_0, dl_s = g("QT", "pickL2") - g("Q0", "pickL2"), g("QT", "pickL2") - g("QS", "pickL2")
    dc_0, dc_s = g("QT", "colAUC") - g("Q0", "colAUC"), g("QT", "colAUC") - g("QS", "colAUC")
    okL = dl_0.mean() <= -0.010 and (dl_0 < 0).all() and dl_s.mean() <= -0.010 and (dl_s < 0).all()
    okC = dc_0.mean() >= 0.005 and (dc_0 > 0).all() and dc_s.mean() >= 0.005 and (dc_s > 0).all()
    res.update(dL2_QT_Q0=dl_0.tolist(), dL2_QT_QS=dl_s.tolist(), dAUC_QT_Q0=dc_0.tolist(), dAUC_QT_QS=dc_s.tolist(),
               pass_L2=bool(okL), pass_col=bool(okC), pass_H_NUS=bool(okL or okC))
    print(f"ΔL2 QT−Q0 {dl_0.mean():+.4f} {dl_0.round(4)} QT−QS {dl_s.mean():+.4f} | ΔAUC QT−Q0 {dc_0.mean():+.4f} {dc_0.round(4)} QT−QS {dc_s.mean():+.4f} "
          f"→ {'PASS' if okL or okC else 'FAIL'}")
    json.dump(res, open(os.path.join(W, "probe_hidden_nusc.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
