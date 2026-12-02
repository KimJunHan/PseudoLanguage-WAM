# 신규(2026-11-27): NAVSIM EPDMS ≥ 92 — 교체 판정기 특징·순차 선택의 벡터화 판(결과는 epdms90/switch_lib 과 같아야 함: check_equiv 로 단언).
"""switch_lib.token_features / ec_select_one / run_sequential 을 token 묶음 단위로 계산한다.
순차 선택은 사슬 위치(0 = 직전 없음, k = 직전의 위치 + 1) 순으로 같은 위치 token 을 한꺼번에 처리한다(직전 token 은 항상 앞 위치).
추가 특징 묶음 'ctx'(token 안 상대 특징) 는 GROUPS 뒤에 붙인다 — ctx 없는 묶음은 기존 특징과 비트 동일.
"""
import numpy as np

from common92 import SL

GROUPS = SL.GROUPS


def prep(d, p, pca):
    """token 고정 부분을 미리 계산."""
    fe = d["feat"].astype(np.float32)
    fn = fe / np.maximum(np.linalg.norm(fe, axis=-1, keepdims=True), 1e-6)
    P = dict(gram=np.einsum("nkd,nmd->nkm", fn, fn), fproj=fe @ pca if pca is not None else None,
             rr=np.argsort(np.argsort(-d["resc"], 1), 1).astype(np.float64),
             ev=np.hypot(d["ego"][:, 3], d["ego"][:, 4]), ea=np.hypot(d["ego"][:, 5], d["ego"][:, 6]),
             r=1 - np.prod(1 - p, -1))
    return P


def ctx_block(d, p, P, idx):
    """'ctx' 묶음 (B,16,Dc): token 안 순위·합의 특징(c 와 무관)."""
    B = len(idx)
    r = P["r"][idx]; veto = d["veto"][idx]; L = d["L"][idx]; tr = d["traj"][idx]; resc = d["resc"][idx]
    rv = np.where(veto, np.inf, r)
    rmin = rv.min(1, keepdims=True); rmin = np.where(np.isfinite(rmin), rmin, r.min(1, keepdims=True))
    rrank = np.argsort(np.argsort(rv, 1), 1) / 15.0
    nlow = (~veto & (r < 0.2)).sum(1, keepdims=True).astype(float)
    nnv = (~veto).sum(1, keepdims=True).astype(float)
    Lmax = L.max(1, keepdims=True)
    Lrank = np.argsort(np.argsort(-L, 1), 1) / 15.0
    D = np.linalg.norm(tr[:, :, None] - tr[:, None], axis=-1)            # (B,16,16)
    dens = (D < 1.0).sum(2).astype(float)
    mean_d = D.mean(2)
    top = d["sel"][idx]
    d_top = D[np.arange(B), :, top]
    lse = resc.max(1, keepdims=True) + np.log(np.exp(resc - resc.max(1, keepdims=True)).sum(1, keepdims=True))
    prank = np.argsort(np.argsort(p[idx], 1), 1) / 15.0                 # (B,16,3) 헤드별 순위
    pmin = p[idx].min(1, keepdims=True)
    cols = [r - rmin, rrank, np.repeat(nlow, 16, 1), np.repeat(nnv, 16, 1), L / np.maximum(Lmax, 1.0), np.repeat(Lmax, 16, 1), Lrank,
            dens, mean_d, d_top, resc - lse]
    out = np.stack(cols, -1)
    return np.concatenate([out, prank, p[idx] - pmin], -1)


def feats(d, p, P, idx, c, pen, groups=GROUPS):
    """token idx (B,), 현재 선택 c (B,), EC 벌점 pen (B,16)(직전 없음 NaN) → (B,16,D). switch_lib.token_features 와 같은 열 순서."""
    B = len(idx); ar = np.arange(B)
    one = lambda v: np.repeat(np.asarray(v, np.float64).reshape(B, 1, -1), 16, 1)
    cols = []
    pi = p[idx]
    if "risk" in groups:
        r = P["r"][idx]
        pc = pi[ar, c]
        cols += [pi, one(pc), pi - pc[:, None], r[..., None], (r - r[ar, c][:, None])[..., None]]
    resc, raw = d["resc"][idx], d["raw"][idx]
    if "score" in groups:
        rr = P["rr"][idx]
        cols += [resc[..., None], one(resc[ar, c]), (resc - resc[ar, c][:, None])[..., None], (raw - raw[ar, c][:, None])[..., None],
                 (raw - raw.max(1, keepdims=True))[..., None], rr[..., None], one(rr[ar, c]), (np.arange(16)[None] == d["sel"][idx][:, None])[..., None]]
    if "len" in groups:
        L = d["L"][idx]
        cols += [L[..., None], one(L[ar, c]), (L / np.maximum(L[ar, c], 1.0)[:, None])[..., None]]
    cols += [d["veto"][idx][..., None].astype(float)]
    if "traj" in groups:
        tr = d["traj"][idx]
        cols += [tr, tr - tr[ar, c][:, None]]
    if "ego" in groups:
        cols += [one(P["ev"][idx]), one(P["ea"][idx]), one(d["cmd"][idx].astype(float)), one((d["prev"][idx] >= 0).astype(float))]
    if "ecpen" in groups:
        e = np.nan_to_num(pen, nan=-1.0)
        cols += [e[..., None], one(e[ar, c]), (e - e[ar, c][:, None])[..., None]]
    if "feat" in groups:
        fp = P["fproj"][idx]
        cols += [P["gram"][idx][ar, :, c][..., None], fp - fp[ar, c][:, None]]
    if "featcos" in groups:   # 시드 사이 묶어 학습할 때: feat16 공간이 모델마다 달라 PCA 열은 빼고 코사인만
        cols += [P["gram"][idx][ar, :, c][..., None]]
    if "ctx" in groups:
        cols += [ctx_block(d, p, P, idx)]
    if "stack" in groups:   # 후보별 하위 점수 예측(교차 적합 바깥 겹 값) — m, c, m − c
        st = P["stack"][idx]
        cols += [st, np.repeat(st[ar, c][:, None], 16, 1), st - st[ar, c][:, None]]
    return np.concatenate([np.asarray(x, np.float64) for x in cols], -1).astype(np.float32)


def ec_select_vec(d, idx, risk, tau, delta, pen, lam):
    """ec_select_one 의 묶음판. pen (B,16) 중 NaN 행 = 직전 없음(규칙 A 만)."""
    B = len(idx); ar = np.arange(B)
    resc, veto, r = d["resc"][idx], d["veto"][idx], risk[idx]
    top = d["sel"][idx]
    rt = r[ar, top]
    Ca = ~veto & (r <= rt[:, None] - delta)
    alt = np.argmax(np.where(Ca, resc, -np.inf), 1)
    s = np.where((rt < tau) | ~Ca.any(1), top, alt)
    has = np.isfinite(pen[:, 0])
    if lam == 0:
        return s
    score = resc - lam * np.nan_to_num(pen)
    Cm = np.where((rt < tau)[:, None], ~veto & (r < tau), np.where((s != top)[:, None], Ca, False))
    Cm[ar, s] = True
    c = np.argmax(np.where(Cm, score, -np.inf), 1)
    return np.where(has, c, s)


def positions(d):
    pos = np.zeros(len(d["prev"]), int)
    for i, pv in enumerate(d["prev"]):
        pos[i] = 0 if pv < 0 else pos[pv] + 1
    return pos


def sequential(d, risk, p, P, rule, ec_pen, lam, model=None, theta=np.inf, groups=GROUPS, restrict="riskcap", return_c=False, pos=None):
    """run_sequential 과 같은 결과(모델이 없으면 기준 c). model.predict 는 (B·16, D) 를 받는다."""
    tau, delta = rule["params"]["tau"], rule["params"]["delta"]
    n = len(d["tokens"])
    pos = positions(d) if pos is None else pos
    pick = np.zeros(n, int); cc = np.zeros(n, int)
    for k in range(pos.max() + 1):
        idx = np.where(pos == k)[0]
        B = len(idx); ar = np.arange(B)
        if k == 0:
            pen = np.full((B, 16), np.nan)
        else:
            pen = ec_pen[idx, pick[d["prev"][idx]]]
        c = ec_select_vec(d, idx, risk, tau, delta, pen, lam)
        cc[idx] = c; pick[idx] = c
        if model is None:
            continue
        X = feats(d, p, P, idx, c, pen, groups)
        g = model.predict(X.reshape(B * 16, -1)).reshape(B, 16)
        g[ar, c] = -np.inf
        g[d["veto"][idx]] = -np.inf
        if restrict == "riskcap":
            r = risk[idx]
            g[r > np.maximum(r[ar, c], tau)[:, None]] = -np.inf
        m = np.argmax(g, 1)
        ok = np.isfinite(g[ar, m]) & (g[ar, m] > theta)
        pick[idx[ok]] = m[ok]
    return (pick, cc) if return_c else pick


def sequential_multi(d, risk, p, P, rule, ec_pen, lam, model, thetas, groups=GROUPS, restrict="riskcap", pos=None):
    """θ 여러 개를 한 번에(θ 마다 경로가 달라 predict 는 θ 마다 따로)."""
    return {th: sequential(d, risk, p, P, rule, ec_pen, lam, model, th, groups, restrict, pos=pos) for th in thetas}


def train_rows(d, p, P, base, ec_pen, EC, rows, groups=GROUPS):
    """switch_lib.train_matrix 의 벡터화판: 행 = token i ∈ rows × (m ≠ c, ¬veto), 라벨 S(m) − S(c), 직전 c 고정."""
    S = SL.token_S(d, EC, base)
    rows = np.asarray(rows)
    pv = d["prev"][rows]
    pen = np.where((pv >= 0)[:, None], ec_pen[rows, base[np.maximum(pv, 0)]], np.nan)
    X = feats(d, p, P, rows, base[rows], pen, groups)
    ar = np.arange(len(rows))
    m = (np.arange(16)[None] != base[rows][:, None]) & ~d["veto"][rows]
    y = S[rows] - S[rows, base[rows]][:, None]
    g = np.repeat(rows[:, None], 16, 1)
    return X[m], y[m], g[m]


def check_equiv(d, risk, p, pen, rule, lam, sw, n=400):
    """앞 n token(사슬 단위로 잘림)에서 벡터판 = 원래 판 단언."""
    keep = np.arange(n)
    while keep[-1] + 1 < len(d["prev"]) and d["prev"][keep[-1] + 1] >= 0:
        keep = np.arange(len(keep) + 1)
    sub = {k: (v[keep] if isinstance(v, np.ndarray) and len(v) == len(d["prev"]) else v) for k, v in d.items()}
    P = prep(sub, p[keep], sw["pca"])
    gs = tuple(sw["groups"])
    a = sequential(sub, risk[keep], p[keep], P, rule, pen[keep], lam, sw["model"], float(sw["theta"]), gs, sw["restrict"])
    b = SL.run_sequential(sub, risk[keep], p[keep], rule, pen[keep], lam, sw["model"], float(sw["theta"]), sw["pca"], gs, sw["restrict"])
    assert np.array_equal(a, b), "벡터 순차 선택이 switch_lib.run_sequential 과 다르다"
    # 특징 비트 동일
    i = int(np.where(sub["prev"] >= 0)[0][0]); c = int(b[i]); pm = pen[keep][i, b[sub["prev"][i]]]
    f1 = SL.token_features(sub, i, p[keep][i], c, pm, sw["pca"], gs)
    f2 = feats(sub, p[keep], P, np.array([i]), np.array([c]), pm[None], gs)[0]
    assert np.allclose(f1, f2, atol=1e-5), np.abs(f1 - f2).max()
    return True


# ------------------------------------------------------------------ 후보별 하위 점수 예측(쌓기)
HEAD_FEAT = ("risk", "score", "len", "traj", "ego", "ctx")
STACK_TARGETS = (("nc", 0), ("dac", 1), ("ddc", 2), ("tlc", 3), ("ttc", 5))


def head_X(d, p, P, idx):
    """c 에 무관한 후보 특징(기준 = 모델 1 순위 sel, EC 벌점 없음)."""
    B = len(idx)
    return feats(d, p, P, idx, d["sel"][idx], np.full((B, 16), np.nan), HEAD_FEAT)


def fit_heads(d, p, P, rows, seed=0, max_iter=300):
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    X = head_X(d, p, P, rows).reshape(len(rows) * 16, -1)
    sub = d["sub"][rows].reshape(len(rows) * 16, -1)
    hs = {}
    for name, k in STACK_TARGETS:
        y = (sub[:, k] < 1).astype(int)
        hs[name] = HistGradientBoostingClassifier(max_iter=max_iter, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0, random_state=seed).fit(X, y)
    hs["ep"] = HistGradientBoostingRegressor(max_iter=max_iter, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0, random_state=seed).fit(X, sub[:, 4])
    return hs


def pred_heads(hs, d, p, P, idx):
    X = head_X(d, p, P, idx).reshape(len(idx) * 16, -1)
    cols = [hs[name].predict_proba(X)[:, 1] for name, _ in STACK_TARGETS]
    ep = hs["ep"].predict(X)
    pm = np.prod([1 - c for c in cols[:4]], 0)
    exp_s = pm * (5 * ep + 5 * (1 - cols[4])) / 10.0
    return np.stack(cols + [ep, pm, exp_s], -1).reshape(len(idx), 16, -1)


def stack_table(d, p, P, train_rows, test_rows, log, salt="inner:"):
    """train_rows 에는 안쪽 2 겹 바깥 값, test_rows 에는 train_rows 전체로 학습한 값. 나머지는 NaN."""
    out = np.full((len(d["prev"]), 16, len(STACK_TARGETS) + 3), np.nan)
    inner = np.array([SL.fold_of(lg, 2, salt) for lg in log[train_rows]])
    for j in range(2):
        hs = fit_heads(d, p, P, train_rows[inner != j])
        out[train_rows[inner == j]] = pred_heads(hs, d, p, P, train_rows[inner == j])
    hs = fit_heads(d, p, P, train_rows)
    out[test_rows] = pred_heads(hs, d, p, P, test_rows)
    return out, hs
