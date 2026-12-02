# 신규(2026-11-27): NAVSIM EPDMS ≥ 92 — 시험 시각 후보 늘리기(16 후보 × 진행 거리 {1, 1.15, 0.9} = 48 후보) + 교체 판정기. 기존 소스 무수정.
"""모델 출력 16 후보 m 마다 경로는 그대로 두고 진행 거리만 f 배로 바꾼 후보(make_aug_modes.stretch)를 더해 48 후보를 만든다.
  - 규칙 A + EC 벌점 선택 c 는 원래 16 후보에서만(현재 최종과 같음).
  - 교체 판정기는 48 후보 중에서 ĝ(m) = 예상 token EPDMS 변화 최대 후보로 바꾼다(위험 상한·θ 는 기존과 같음).
  - 늘린 후보의 안전 헤드 위험 = 같은 헤드에 늘린 궤적(+ 원 후보 query 특징)을 넣은 값. rescore·logit 은 원 후보 값, 특징 'aug' 에 f 를 넣는다.
  - EC·EC 벌점은 직전 token 에서 **실제로 낸**(늘린 것일 수 있는) 궤적 기준. 배포 시 연산: 궤적 기하 변환 + 안전 헤드 32 행 + GBDT 48 행(CPU).
K = 16 으로 자르면(첫 16 열) 기존 교체 판정기와 같은 구조가 된다(기준 비교용).
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common92 as K92  # noqa: E402
from common92 import E, SL, TS  # noqa: E402

sys.path.insert(0, os.path.join(HERE, "..", "safety_scorer"))
import common as C  # noqa: E402

FACS = (1.15, 0.9)
AUG = "results/navsim_epdms92_20261127/aug"


def aug_name(dump_dir, seed, split):
    b = os.path.basename(dump_dir.rstrip("/"))
    if b == "held_s0":
        return "s0_held"
    if b == "tune_s0":
        return "tune_s0"
    return b


def load48(dirs, chains, split, ego, seed, heads_pt):
    d = SL.load_multi(dirs, chains, split, ego)
    n = len(d["tokens"])
    pos = {t: i for i, t in enumerate(d["tokens"])}
    blocks = []
    for f in FACS:
        parts, sts = [], []
        for dd in dirs:
            ad = os.path.join(AUG, f"{aug_name(dd, seed, split)}_f{f}")
            parts.append(C.load_dir(ad))
            s = np.load(os.path.join(ad, "score", "scores.npz"))
            sts.append(s["states16"])
        b = C.concat(parts)
        b["states"] = np.concatenate(sts)
        idx = np.array([pos[t] for t in b["tokens"]])
        inv = np.empty(n, int); inv[idx] = np.arange(n)
        b = {k: v[inv] for k, v in b.items()}
        assert np.array_equal(b["tokens"], d["tokens"])
        assert np.array_equal(b["sel"], d["sel"]) and np.allclose(b["resc"], d["resc"])
        blocks.append(b)
    # 늘린 궤적 poses: modes.npz 에서(token 순서 맞춤)
    for b, f in zip(blocks, FACS):
        ps, tk = [], []
        for dd in dirs:
            z = np.load(os.path.join(AUG, f"{aug_name(dd, seed, split)}_f{f}", "modes.npz"))
            ps.append(z["poses16"]); tk.append(z["tokens"].astype(str))
        ps = np.concatenate(ps); tk = np.concatenate(tk)
        b["poses"] = ps[[{t: i for i, t in enumerate(tk)}[t] for t in d["tokens"]]].astype(np.float64)
    risk16, p16 = E.safety_risk(d, heads_pt)
    rp = [E.safety_risk(b, heads_pt) for b in blocks]
    D = dict(d)
    for k in ("feat", "traj", "veto", "L", "resc", "raw", "sub", "states", "poses"):
        D[k] = np.concatenate([d[k]] + [b[k] for b in blocks], 1)
    D["fac"] = np.repeat(np.array((1.0,) + FACS), 16)
    D["src"] = np.tile(np.arange(16), 1 + len(FACS))
    risk = np.concatenate([risk16] + [r for r, _ in rp], 1)
    p = np.concatenate([p16] + [q for _, q in rp], 1)
    return d, D, risk16, p16, risk, p


def ec48(D, path):
    if os.path.exists(path):
        z = np.load(path)
        if np.array_equal(z["tokens"], D["tokens"]):
            return z["EC"]
    n, Kc = len(D["tokens"]), D["states"].shape[1]
    EC = np.full((n, Kc, Kc), np.nan, np.float32)
    for i in range(n):
        pv = D["prev"][i]
        if pv >= 0:
            EC[i] = E.pair_ec_matrix(D["states"][i], D["states"][pv], D["start"][i] - D["start"][pv])[0]
    np.savez(path, tokens=D["tokens"], EC=EC)
    return EC


def _kin(D, i, Pp):
    """ec_lib.kin_features 와 같은 식, 직전 궤적 Pp 를 직접 받고 현재 K 후보 전부에 대해."""
    p = D["prev"][i]
    Pc = D["poses"][i]
    vc, ac, wc, wdc = E._profiles(Pc)
    vp, ap, wp, wdp = E._profiles(Pp[None])
    dv = vc[:, :7] - vp[:, 1:8]; da = ac[:, :6] - ap[:, 1:7]; dw = wc[:, :7] - wp[:, 1:8]; dwd = wdc[:, :6] - wdp[:, 1:7]
    Pp_c = E.to_cur_frame(Pp[1:8], D["ego"][p], D["ego"][i])
    dp = np.linalg.norm(Pc[:, :7, :2] - Pp_c[None, :, :2], axis=-1)
    ev = float(np.hypot(*D["ego"][i, 3:5])); ea = float(np.hypot(*D["ego"][i, 5:7]))
    Kc = len(Pc)
    return np.stack([np.sqrt((dv ** 2).mean(1)), np.sqrt((da ** 2).mean(1)), np.sqrt((dw ** 2).mean(1)), np.sqrt((dwd ** 2).mean(1)),
                     np.abs(da).max(1), np.abs(dw).max(1), np.sqrt((dp ** 2).mean(1)), dp[:, -1],
                     vc[:, 0] - ev, np.full(Kc, vp[0, 1] - ev), np.full(Kc, ev), np.full(Kc, ea)], -1)


def pen48(D, ec_model, path):
    """(n, K 직전, K 현재) EC 실패 예측."""
    if os.path.exists(path):
        z = np.load(path)
        if np.array_equal(z["tokens"], D["tokens"]):
            return z["P"]
    n, Kc = len(D["tokens"]), D["poses"].shape[1]
    rows = np.where(D["prev"] >= 0)[0]
    P = np.full((n, Kc, Kc), np.nan, np.float32)
    for s in range(0, len(rows), 2000):
        rr = rows[s:s + 2000]
        F = np.stack([np.stack([_kin(D, i, D["poses"][D["prev"][i], j]) for j in range(Kc)]) for i in rr]).astype(np.float32)
        P[rr] = ec_model.predict_proba(F.reshape(-1, E.N_KIN))[:, 1].reshape(len(rr), Kc, Kc)
    np.savez(path, tokens=D["tokens"], P=P)
    return P


def check_kin(D, d, n=50):
    """K 판 운동학 특징 = ec_lib.kin_features(원래 16 후보·원래 직전 후보)."""
    rows = np.where(d["prev"] >= 0)[0][:n]
    for i in rows:
        for j in (0, 7):
            a = E.kin_features(d, i, j)
            b = _kin(D, i, D["poses"][D["prev"][i], j])[:16]
            assert np.allclose(a, b, atol=1e-9), np.abs(a - b).max()


# ------------------------------------------------------------------ 특징·선택(K 후보 일반)
def prep(D, p, pca):
    fe = D["feat"].astype(np.float32)
    fn = fe / np.maximum(np.linalg.norm(fe, axis=-1, keepdims=True), 1e-6)
    return dict(fn=fn, fproj=(fe @ pca) if pca is not None else None, rr=np.argsort(np.argsort(-D["resc"], 1), 1).astype(np.float64),
                ev=np.hypot(D["ego"][:, 3], D["ego"][:, 4]), ea=np.hypot(D["ego"][:, 5], D["ego"][:, 6]), r=1 - np.prod(1 - p, -1))


def feats(D, p, P, idx, c, pen, aug=True):
    """(B, K, F). 열 = switch_lib.token_features 의 묶음(risk·score·len·veto·traj·ego·ecpen·feat) + aug(f, f − f_c)."""
    B = len(idx); ar = np.arange(B); Kc = D["traj"].shape[1]
    one = lambda v: np.repeat(np.asarray(v, np.float64).reshape(B, 1, -1), Kc, 1)
    pi = p[idx]; r = P["r"][idx]; pc = pi[ar, c]
    cols = [pi, one(pc), pi - pc[:, None], r[..., None], (r - r[ar, c][:, None])[..., None]]
    resc, raw = D["resc"][idx], D["raw"][idx]; rr = P["rr"][idx]
    cols += [resc[..., None], one(resc[ar, c]), (resc - resc[ar, c][:, None])[..., None], (raw - raw[ar, c][:, None])[..., None],
             (raw - raw.max(1, keepdims=True))[..., None], rr[..., None], one(rr[ar, c]), (np.arange(Kc)[None] == D["sel"][idx][:, None])[..., None]]
    L = D["L"][idx]
    cols += [L[..., None], one(L[ar, c]), (L / np.maximum(L[ar, c], 1.0)[:, None])[..., None]]
    cols += [D["veto"][idx][..., None].astype(float)]
    tr = D["traj"][idx]
    cols += [tr, tr - tr[ar, c][:, None]]
    cols += [one(P["ev"][idx]), one(P["ea"][idx]), one(D["cmd"][idx].astype(float)), one((D["prev"][idx] >= 0).astype(float))]
    e = np.nan_to_num(pen, nan=-1.0)
    cols += [e[..., None], one(e[ar, c]), (e - e[ar, c][:, None])[..., None]]
    fn = P["fn"][idx]
    cols += [np.einsum("bkd,bd->bk", fn, fn[ar, c])[..., None]]
    if P["fproj"] is not None:
        fp = P["fproj"][idx]
        cols += [fp - fp[ar, c][:, None]]
    if aug:
        fac = np.broadcast_to(D["fac"][None], (B, Kc))
        cols += [fac[..., None], (fac - fac[ar, c][:, None])[..., None]]
    return np.concatenate([np.asarray(x, np.float64) for x in cols], -1).astype(np.float32)


def c_select(d16, idx, risk16, rule, pen16, lam):
    import fastsw as FS
    return FS.ec_select_vec(d16, idx, risk16, rule["params"]["tau"], rule["params"]["delta"], pen16, lam)


def sequential(D, d16, risk16, risk, p, P, rule, PEN, lam, Kc, model=None, theta=np.inf, pos=None, aug=True):
    """출력 pick ∈ [0, Kc). c 는 원래 16 후보에서. PEN (n, K48, K48)."""
    tau = rule["params"]["tau"]
    n = len(D["tokens"])
    pick = np.zeros(n, int); cc = np.zeros(n, int)
    for k in range(pos.max() + 1):
        idx = np.where(pos == k)[0]; B = len(idx); ar = np.arange(B)
        if k == 0:
            pen = np.full((B, Kc), np.nan)
        else:
            pen = PEN[idx, pick[D["prev"][idx]], :Kc].astype(np.float64)
        c = c_select(d16, idx, risk16, rule, pen[:, :16], lam)
        cc[idx] = c; pick[idx] = c
        if model is None:
            continue
        Dk = _view(D, Kc)
        X = feats(Dk, p[:, :Kc], P, idx, c, pen, aug)
        g = model.predict(X.reshape(B * Kc, -1)).reshape(B, Kc)
        g[ar, c] = -np.inf
        g[Dk["veto"][idx]] = -np.inf
        rk = risk[idx, :Kc]
        g[rk > np.maximum(rk[ar, c], tau)[:, None]] = -np.inf
        m = np.argmax(g, 1)
        ok = np.isfinite(g[ar, m]) & (g[ar, m] > theta)
        pick[idx[ok]] = m[ok]
    return pick, cc


_VIEWS = {}


def _view(D, Kc):
    key = (id(D), Kc)
    if key not in _VIEWS:
        V = dict(D)
        for k in ("feat", "traj", "veto", "L", "resc", "raw", "sub", "states", "poses"):
            V[k] = D[k][:, :Kc]
        V["fac"] = D["fac"][:Kc]
        _VIEWS[key] = V
    return _VIEWS[key]


def token_scores(D, EC, pick):
    """출력 pick (n,) → token EPDMS (n,), EC 값 (n,)(직전 없음 NaN), 하위 점수 (n,8)."""
    n = len(pick); ar = np.arange(n)
    sub = D["sub"][ar, pick]
    ec = np.full(n, np.nan)
    hp = D["prev"] >= 0
    ec[hp] = EC[np.where(hp)[0], pick[hp], pick[D["prev"][hp]]]
    _, e = K92.attribute_sub(sub, ec)
    return e, ec, sub


def S_table(D, EC, base, Kc):
    """직전 base 고정 (n, Kc) token EPDMS."""
    s = D["sub"][:, :Kc]
    mp = s[..., 0] * s[..., 1] * s[..., 2] * s[..., 3]
    w = 5 * s[..., 4] + 5 * s[..., 5] + 2 * s[..., 6] + 2 * s[..., 7]
    n = len(base)
    S = mp * w / 14.0
    hp = np.where(D["prev"] >= 0)[0]
    ecv = EC[hp, :Kc, base[D["prev"][hp]]]
    S[hp] = mp[hp] * (w[hp] + 2 * ecv) / 16.0
    return S


def train_rows(D, p, P, base, PEN, EC, rows, Kc, aug=True):
    S = S_table(D, EC, base, Kc)
    rows = np.asarray(rows)
    pv = D["prev"][rows]
    pen = np.where((pv >= 0)[:, None], PEN[rows, base[np.maximum(pv, 0)], :Kc], np.nan)
    Dk = _view(D, Kc)
    X = feats(Dk, p[:, :Kc], P, rows, base[rows], pen, aug)
    m = (np.arange(Kc)[None] != base[rows][:, None]) & ~Dk["veto"][rows]
    y = S[rows] - S[rows, base[rows]][:, None]
    g = np.repeat(rows[:, None], Kc, 1)
    return X[m], y[m], g[m]


def summarize(D, EC, pick, base):
    e, ec, sub = token_scores(D, EC, pick)
    eb, _, _ = token_scores(D, EC, base)
    out = dict(epdms=float(e.mean() * 100), ec=float(np.nanmean(ec) * 100))
    for j, k in enumerate(E.SUB):
        out[k] = float(sub[:, j].mean() * 100)
    out["aug_frac"] = float((pick >= 16).mean() * 100)
    return out, e, eb


# ------------------------------------------------------------------ 한 걸음 앞 보기(look-ahead) 라벨
def next_index(D):
    nx = -np.ones(len(D["prev"]), int)
    hp = np.where(D["prev"] >= 0)[0]
    nx[D["prev"][hp]] = hp
    return nx


def lookahead_S(D, d16, risk16, rule, PEN, EC, rows, Kc, lam):
    """rows 의 token i 에서 후보 m 을 냈을 때 다음 token(있으면)의 기준 선택 c'(m) 과 그 token EPDMS (len(rows), Kc). 다음 token 없으면 0."""
    nx = next_index(D)[rows]
    out = np.zeros((len(rows), Kc))
    has = nx >= 0
    if not has.any():
        return out
    j = nx[has]
    B = len(j)
    s = D["sub"][:, :16]
    mp = s[..., 0] * s[..., 1] * s[..., 2] * s[..., 3]
    w = 5 * s[..., 4] + 5 * s[..., 5] + 2 * s[..., 6] + 2 * s[..., 7]
    for m in range(Kc):
        pen = PEN[j, m, :16].astype(np.float64)
        cn = c_select(d16, j, risk16, rule, pen, lam)
        ecv = EC[j, cn, m]
        out[np.where(has)[0], m] = mp[j, cn] * (w[j, cn] + 2 * ecv) / 16.0
    return out


def train_rows_la(D, d16, risk16, rule, p, P, base, PEN, EC, rows, Kc, lam, aug=True, wla=1.0):
    """train_rows 와 같고 라벨에 다음 token 기준 선택 점수 변화(wla 배)를 더한다."""
    X, y, g = train_rows(D, p, P, base, PEN, EC, rows, Kc, aug)
    rows = np.asarray(rows)
    LA = lookahead_S(D, d16, risk16, rule, PEN, EC, rows, Kc, lam)
    m = (np.arange(Kc)[None] != base[rows][:, None]) & ~D["veto"][rows][:, :Kc]
    dla = LA - LA[np.arange(len(rows)), base[rows]][:, None]
    return X, y + wla * dla[m], g
