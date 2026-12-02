# 신규(2026-11-23): navtest EPDMS ≥ 90 작업 — '교체 판정기'(현재 최종 선택 → 다른 후보) 공통부. 기존 소스 무수정.
"""현재 최종 선택 = 규칙 A(안전 헤드 τ 0.2·δ 0.1) + 직전 프레임 EC 실패 벌점 선택(ec_consistency, A_then_pen, λ 10) = c.
교체 판정기: 후보 m 마다 token EPDMS 변화 g(m) = S(m) − S(c) 를 GBDT 회귀로 예측(ĝ), max_m ĝ(m) > θ 이면 m 으로 바꾼다.
  S = 직전 token 의 '실제로 낸' 선택을 고정한 EC 포함 token EPDMS(직전 없으면 /14 식).
배포 가능성: 특징은 모델 출력(16 후보 궤적·rescore·원시 logit·거부 표시·feat16), 안전 헤드 확률, EC 벌점 예측(운동학), 자차 속도·가속도·명령만.
인과 순차: 사슬을 시각 순으로 훑으며 c 와 ĝ 모두 직전 token 에서 '이 규칙이 실제로 고른' 후보에 의존한다.
"""
import hashlib
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "ec_consistency"))
sys.path.insert(0, os.path.join(HERE, "..", "safety_scorer"))
import common as C  # noqa: E402
import ec_lib as E  # noqa: E402

N_PCA = 16


def fold_of(log, k=2, salt="fold:"):
    return int.from_bytes(hashlib.sha256((salt + log).encode()).digest()[:8], "big") % k


# ------------------------------------------------------------------ 자료(여러 덤프 폴더를 한 분할로)
def load_multi(dump_dirs, chains_npz, split, ego_npz, need_scores=True):
    """ec_lib.load_split 과 같은 정합 검사(사슬·공식 이웃 규칙)를 여러 덤프 폴더를 이어 붙인 자료에 적용한다."""
    parts, sc, md = [], [], []
    for dd in dump_dirs:
        parts.append(C.load_dir(dd) if need_scores else C.load_modes_only(dd))
        md.append(np.load(os.path.join(dd, "modes.npz")))
        if need_scores:
            sc.append(np.load(os.path.join(dd, "score", "scores.npz")))
    d = C.concat(parts)
    ch = np.load(chains_npz)
    ci = {t: i for i, t in enumerate(ch["tokens"].astype(str))}
    if len(set(d["tokens"])) != len(d["tokens"]):
        raise RuntimeError("덤프 폴더 사이 token 중복")
    idx = np.array([ci[t] for t in d["tokens"]])
    if not (ch["split"][idx] == split).all():
        raise RuntimeError(f"덤프에 {split} 아닌 token")
    want = set(ch["tokens"][ch["split"] == split].astype(str))
    if set(d["tokens"]) != want:
        raise RuntimeError(f"{split}: 덤프 token {len(d['tokens'])} ≠ 사슬 목록 {len(want)}")
    order = np.lexsort((ch["ts_us"][idx], ch["chain"][idx]))
    out = {k: v[order] for k, v in d.items()}
    cat = lambda key, src: np.concatenate([s[key] for s in src])[order]
    out["poses"] = cat("poses16", md).astype(np.float64)
    out["cmd"] = cat("cmd", md)
    if need_scores:
        for s, m in zip(sc, md):
            if not np.array_equal(s["tokens"], m["tokens"]):
                raise RuntimeError("scores/modes token 불일치")
        out["states"] = cat("states16", sc)
        out["start"] = cat("start_time_s", sc)
        out["log"] = cat("log_name", sc).astype(str)
    else:
        out["log"] = ch["log"][idx][order].astype(str)
    ez = np.load(ego_npz)
    ei = {t: k for k, t in enumerate(ez["tokens"].astype(str))}
    out["ego"] = ez["ego"][[ei[t] for t in out["tokens"]]]
    if need_scores:
        mc_ego = cat("ego", sc)
        dd = out["ego"] - mc_ego
        dd[:, 2] = (dd[:, 2] + np.pi) % (2 * np.pi) - np.pi
        lim = np.array([1e-3, 1e-3, 1e-2, 1e-3, 1e-3, 1e-3, 1e-3])
        if (np.abs(dd).max(0) > lim).any():
            raise RuntimeError(f"infos 자차 값이 지표 캐시와 {np.abs(dd).max(0)} 다르다")
    out["chain"] = ch["chain"][idx][order]
    prev_tok = ch["prev"][idx][order].astype(str)
    pos = {t: i for i, t in enumerate(out["tokens"])}
    out["prev"] = np.array([pos[p] if p else -1 for p in prev_tok])
    if need_scores:
        for i, p in enumerate(out["prev"]):
            if p < 0:
                continue
            dt = out["start"][i] - out["start"][p]
            if p != i - 1 or out["log"][p] != out["log"][i] or not 0 < dt <= 0.55:
                raise RuntimeError(f"사슬 정합 위반 {out['tokens'][i]}")
    return out


def ec_tables(d, path, check=200):
    if os.path.exists(path):
        z = np.load(path)
        if np.array_equal(z["tokens"], d["tokens"]):
            return z["EC"]
    EC, RMS = E.pair_tables(d, check=check)
    np.savez(path, tokens=d["tokens"], EC=EC)
    return EC


def kin_all(d):
    n = len(d["tokens"])
    F = np.full((n, 16, 16, E.N_KIN), np.nan, np.float32)
    for i in range(n):
        if d["prev"][i] >= 0:
            for j in range(16):
                F[i, j] = E.kin_features(d, i, j)
    return F


def ec_pen_table(ec_model, F):
    rows = np.where(np.isfinite(F[:, 0, 0, 0]))[0]
    P = np.full(F.shape[:3], np.nan)
    if len(rows):
        P[rows] = ec_model.predict_proba(F[rows].reshape(-1, E.N_KIN))[:, 1].reshape(len(rows), 16, 16)
    return P   # (n, j_prev, m)


# ------------------------------------------------------------------ 특징
def fit_pca(feat, n=N_PCA, stride=7):
    fe = feat.reshape(-1, feat.shape[-1])[::stride].astype(np.float32)
    mu = fe.mean(0)
    _, _, Vt = np.linalg.svd(fe - mu, full_matrices=False)
    return Vt[:n].T.astype(np.float32)


GROUPS = ("risk", "score", "len", "traj", "ego", "ecpen", "feat")


def token_features(d, i, p_i, c, ecpen_m, pca, groups=GROUPS):
    """token i 의 16 후보 특징 (16, D). p_i (16,3) 안전 헤드 확률, c 현재 선택, ecpen_m (16,) 직전 실제 선택 기준 EC 실패 예측(직전 없으면 NaN)."""
    cols = []
    if "risk" in groups:
        r = 1 - np.prod(1 - p_i, -1)
        cols += [p_i, np.repeat(p_i[c][None], 16, 0), p_i - p_i[c], r[:, None], (r - r[c])[:, None]]
    resc, raw = d["resc"][i], d["raw"][i]
    if "score" in groups:
        rr = np.argsort(np.argsort(-resc))
        cols += [resc[:, None], np.full((16, 1), resc[c]), (resc - resc[c])[:, None], (raw - raw[c])[:, None], (raw - raw.max())[:, None],
                 rr[:, None], np.full((16, 1), rr[c]), (np.arange(16) == d["sel"][i])[:, None]]
    if "len" in groups:
        L = d["L"][i]
        cols += [L[:, None], np.full((16, 1), L[c]), (L / max(L[c], 1.0))[:, None]]
    cols += [d["veto"][i][:, None].astype(float)]
    if "traj" in groups:
        tr = d["traj"][i]
        cols += [tr, tr - tr[c]]
    if "ego" in groups:
        ev = np.hypot(*d["ego"][i, 3:5]); ea = np.hypot(*d["ego"][i, 5:7])
        cols += [np.full((16, 1), ev), np.full((16, 1), ea), np.full((16, 1), float(d["cmd"][i])), np.full((16, 1), float(d["prev"][i] >= 0))]
    if "ecpen" in groups:
        e = np.nan_to_num(ecpen_m, nan=-1.0)
        cols += [e[:, None], np.full((16, 1), e[c]), (e - e[c])[:, None]]
    if "feat" in groups:
        fe = d["feat"][i].astype(np.float32)
        fn = fe / np.maximum(np.linalg.norm(fe, axis=-1, keepdims=True), 1e-6)
        cols += [(fn @ fn[c])[:, None], (fe - fe[c]) @ pca]
    return np.concatenate([np.asarray(x, np.float64).reshape(16, -1) for x in cols], -1).astype(np.float32)


# ------------------------------------------------------------------ 순차 선택
def ec_select_one(d, i, risk_i, tau, delta, pen_m, lam):
    """ec_lib.sequential_select(mode A_then_pen) 의 token 하나(같은 식)."""
    resc, veto, r = d["resc"][i], d["veto"][i], risk_i
    top0 = int(d["sel"][i])
    s = E.rule_a_one(r, resc, veto, top0, tau, delta, resc)
    if pen_m is None or lam == 0:
        return s
    score = resc - lam * pen_m
    if r[top0] < tau:
        Cm = ~veto & (r < tau)
    elif s != top0:
        Cm = ~veto & (r <= r[top0] - delta)
    else:
        Cm = np.zeros(16, bool)
    Cm[s] = True
    return int(np.argmax(np.where(Cm, score, -np.inf)))


def run_sequential(d, risk, p, rule, ec_pen, lam, switch=None, theta=np.inf, pca=None, groups=GROUPS, restrict=None, return_c=False):
    """switch: 회귀 모델(또는 None) — ĝ(m) 예측. restrict: None | 'riskcap'(교체 대상 위험 ≤ max(위험_c, τ)).
    반환 pick (n,), c (n,) 교체 전 선택."""
    tau, delta = rule["params"]["tau"], rule["params"]["delta"]
    n = len(d["tokens"])
    pick = np.zeros(n, int)
    cc = np.zeros(n, int)
    for i in range(n):
        pv = d["prev"][i]
        pen_m = ec_pen[i, pick[pv]] if pv >= 0 else None
        c = ec_select_one(d, i, risk[i], tau, delta, pen_m, lam)
        cc[i] = c
        pick[i] = c
        if switch is not None:
            X = token_features(d, i, p[i], c, pen_m if pen_m is not None else np.full(16, np.nan), pca, groups)
            g = switch.predict(X)
            g[c] = -np.inf
            g[d["veto"][i]] = -np.inf
            if restrict == "riskcap":
                g[risk[i] > max(risk[i][c], tau)] = -np.inf
            m = int(np.argmax(g))
            if np.isfinite(g[m]) and g[m] > theta:
                pick[i] = m
    return (pick, cc) if return_c else pick


def token_S(d, EC, pick):
    """직전 실제 선택 고정 (n,16) token EPDMS."""
    n = len(pick)
    e14, e1, e0 = E.all_epdms(d)
    S = np.empty((n, 16))
    for i in range(n):
        pv = d["prev"][i]
        S[i] = e14[i] if pv < 0 else np.where(EC[i, :, pick[pv]] > 0.5, e1[i], e0[i])
    return S


def train_matrix(d, p, c, ec_pen, EC, pca, groups=GROUPS, rows=None, return_rows=False):
    """학습 행: token i ∈ rows, 후보 m ≠ c_i, ¬veto. 라벨 g = S(m) − S(c), S 는 직전 token 의 c 고정(교체 없는 파이프라인 기준)."""
    S = token_S(d, EC, c)
    rows = np.arange(len(c)) if rows is None else rows
    X, y, g = [], [], []
    for i in rows:
        pv = d["prev"][i]
        pen_m = ec_pen[i, c[pv]] if pv >= 0 else np.full(16, np.nan)
        F = token_features(d, i, p[i], c[i], pen_m, pca, groups)
        m = (np.arange(16) != c[i]) & ~d["veto"][i]
        X.append(F[m]); y.append(S[i, m] - S[i, c[i]]); g.append(np.full(int(m.sum()), i))
    if return_rows:
        return np.concatenate(X), np.concatenate(y), np.concatenate(g)
    return np.concatenate(X), np.concatenate(y)


def fit_switch(X, y, seed=0, max_iter=400, lr=0.05, leaves=31):
    from sklearn.ensemble import HistGradientBoostingRegressor
    m = HistGradientBoostingRegressor(max_iter=max_iter, learning_rate=lr, max_leaf_nodes=leaves, l2_regularization=1.0, random_state=seed)
    m.fit(X, y)
    return m


# ------------------------------------------------------------------ 빠른 경로(결과는 run_sequential 과 같음 — 호출자가 일부를 단언)
def precompute(d, risk, p, rule, ec_pen, lam, switch=None, pca=None, groups=GROUPS, batch_rows=400000):
    """직전 실제 선택 j(0..15) 마다 c(i, j) 와 ĝ(i, j, ·) 를 미리 계산한다. 직전 없는 token 은 j 와 무관(모든 j 에 같은 값).
    반환 Cij (n,16) int, Gij (n,16,16) float(switch 없으면 None)."""
    tau, delta = rule["params"]["tau"], rule["params"]["delta"]
    n = len(d["tokens"])
    Cij = np.zeros((n, 16), int)
    feats, idx = [], []
    for i in range(n):
        has = d["prev"][i] >= 0
        for j in range(16 if has else 1):
            pen_m = ec_pen[i, j] if has else None
            c = ec_select_one(d, i, risk[i], tau, delta, pen_m, lam)
            if has:
                Cij[i, j] = c
            else:
                Cij[i, :] = c
            if switch is not None:
                feats.append(token_features(d, i, p[i], c, pen_m if has else np.full(16, np.nan), pca, groups))
                idx.append((i, j, has))
    if switch is None:
        return Cij, None
    X = np.concatenate(feats)
    g = np.concatenate([switch.predict(X[k:k + batch_rows]) for k in range(0, len(X), batch_rows)]).reshape(-1, 16)
    Gij = np.zeros((n, 16, 16))
    for r, (i, j, has) in enumerate(idx):
        if has:
            Gij[i, j] = g[r]
        else:
            Gij[i, :] = g[r]
    return Cij, Gij


def fast_sequential(d, risk, rule, Cij, Gij, theta, restrict=None, return_c=False):
    tau = rule["params"]["tau"]
    n = len(d["tokens"])
    pick = np.zeros(n, int); cc = np.zeros(n, int)
    for i in range(n):
        pv = d["prev"][i]
        j = pick[pv] if pv >= 0 else 0
        c = Cij[i, j]
        cc[i] = pick[i] = c
        if Gij is None:
            continue
        g = Gij[i, j].copy()
        g[c] = -np.inf
        g[d["veto"][i]] = -np.inf
        if restrict == "riskcap":
            g[risk[i] > max(risk[i][c], tau)] = -np.inf
        m = int(np.argmax(g))
        if np.isfinite(g[m]) and g[m] > theta:
            pick[i] = m
    return (pick, cc) if return_c else pick


class Bag:
    """로그 단위 부트스트랩 B 개 GBDT 회귀의 평균(분산 줄이기). predict 만 제공."""

    def __init__(self, models):
        self.models = models

    def predict(self, X):
        return np.mean([m.predict(X) for m in self.models], 0)


def fit_bag(X, y, groups, B=5, seed=0, **kw):
    r = np.random.default_rng(seed)
    ug, inv = np.unique(groups, return_inverse=True)
    ms = []
    for b in range(B):
        w = np.bincount(r.integers(0, len(ug), len(ug)), minlength=len(ug))[inv]
        keep = np.repeat(np.arange(len(y)), w)
        ms.append(fit_switch(X[keep], y[keep], seed=seed + b, **kw))
    return Bag(ms)
