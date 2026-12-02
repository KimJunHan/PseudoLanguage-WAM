# 신규(2026-11-30): NAVSIM EPDMS ≥ 92 언어 경로 공통부 — stage2_lib(feats2·sequential2·train_rows2·mheads_table) 사본에 'lang'/'langS' 특징 묶음 추가.
"""docs/navsim_epdms92_lang_20261130.md §0.3. 원본 stage2_lib 무수정.
'lang'  = d["lf"]  (실제 교사 답 × 후보 기하) [m, m − c]
'langS' = d["lfS"] (로그 단위 섞인 교사 답, 언어 절제 대조) [m, m − c]
안전 헤드 4 열(nc, dac, ttc, ddc) GBDT: 입력 = fastsw.head_X + 지도 mf + (lf | lfS | 없음).
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "epdms92"))
import fastsw as FS  # noqa: E402
import stage2_lib as S2  # noqa: E402
from common92 import SL  # noqa: E402

LANG_KEYS = {"lang": "lf", "langS": "lfS"}


def feats3(d, p, P, idx, c, pen, groups):
    base = S2.feats2(d, p, P, idx, c, pen, tuple(g for g in groups if g not in LANG_KEYS))
    ar = np.arange(len(idx))
    extra = []
    for g, key in LANG_KEYS.items():
        if g in groups:
            lf = d[key][idx]
            extra += [lf, lf - lf[ar, c][:, None]]
    if not extra:
        return base
    return np.concatenate([base] + [x.astype(np.float32) for x in extra], -1)


def sequential3(d, risk, p, P, rule, ec_pen, lam, model=None, theta=np.inf, groups=FS.GROUPS, restrict="riskcap", pos=None):
    """stage2_lib.sequential2 와 같은 절차(특징만 feats3)."""
    tau, delta = rule["params"]["tau"], rule["params"]["delta"]
    n = len(d["tokens"])
    pos = FS.positions(d) if pos is None else pos
    pick = np.zeros(n, int)
    for k in range(pos.max() + 1):
        idx = np.where(pos == k)[0]
        B = len(idx); ar = np.arange(B)
        pen = np.full((B, 16), np.nan) if k == 0 else ec_pen[idx, pick[d["prev"][idx]]]
        c = FS.ec_select_vec(d, idx, risk, tau, delta, pen, lam)
        pick[idx] = c
        if model is None:
            continue
        X = feats3(d, p, P, idx, c, pen, groups)
        g = model.predict(X.reshape(B * 16, -1)).reshape(B, 16)
        g[ar, c] = -np.inf
        g[d["veto"][idx]] = -np.inf
        if restrict == "riskcap":
            r = risk[idx]
            g[r > np.maximum(r[ar, c], tau)[:, None]] = -np.inf
        m = np.argmax(g, 1)
        ok = np.isfinite(g[ar, m]) & (g[ar, m] > theta)
        pick[idx[ok]] = m[ok]
    return pick


def train_rows3(d, p, P, base, ec_pen, EC, rows, groups):
    S = SL.token_S(d, EC, base)
    rows = np.asarray(rows)
    pv = d["prev"][rows]
    pen = np.where((pv >= 0)[:, None], ec_pen[rows, base[np.maximum(pv, 0)]], np.nan)
    X = feats3(d, p, P, rows, base[rows], pen, groups)
    m = (np.arange(16)[None] != base[rows][:, None]) & ~d["veto"][rows]
    y = S[rows] - S[rows, base[rows]][:, None]
    g = np.repeat(rows[:, None], 16, 1)
    return X[m], y[m], g[m]


# ------------------------------------------------------------------ 안전 헤드 4 열
HEAD_COLS = (("nc", 0), ("dac", 1), ("ttc", 5), ("ddc", 2))   # d["sub"] 열 → p' 순서 (nc, dac, ttc, ddc)


def lhead_X(d, p, P, idx, lkey):
    parts = [FS.head_X(d, p, P, idx), d["mf"][idx].astype(np.float32)]
    if lkey is not None:
        parts.append(d[lkey][idx].astype(np.float32))
    return np.concatenate(parts, -1)


def fit_lheads(d, p, P, rows, lkey, seed=0, max_iter=300):
    from sklearn.ensemble import HistGradientBoostingClassifier
    X = lhead_X(d, p, P, rows, lkey).reshape(len(rows) * 16, -1)
    sub = d["sub"][rows].reshape(len(rows) * 16, -1)
    return {nm: HistGradientBoostingClassifier(max_iter=max_iter, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0,
                                               random_state=seed).fit(X, (sub[:, k] < 1).astype(int)) for nm, k in HEAD_COLS}


def pred_lheads(hs, d, p, P, idx, lkey):
    X = lhead_X(d, p, P, idx, lkey).reshape(len(idx) * 16, -1)
    return np.stack([hs[nm].predict_proba(X)[:, 1].reshape(len(idx), 16) for nm, _ in HEAD_COLS], -1)


def lheads_table(d, p, P, train_rows, test_rows, log, lkey, salt="inner:"):
    """stage2_lib.mheads_table 과 같은 교차 적합(4 열 전부 GBDT)."""
    out = np.full((len(d["prev"]), 16, 4), np.nan)
    inner = np.array([SL.fold_of(lg, 2, salt) for lg in log[train_rows]])
    for j in range(2):
        hs = fit_lheads(d, p, P, train_rows[inner != j], lkey)
        out[train_rows[inner == j]] = pred_lheads(hs, d, p, P, train_rows[inner == j], lkey)
    hs = fit_lheads(d, p, P, train_rows, lkey)
    if len(test_rows):
        out[test_rows] = pred_lheads(hs, d, p, P, test_rows, lkey)
    return out
