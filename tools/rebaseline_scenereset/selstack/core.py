# 수정(2026-12-03): 장면 경계 초기화 재기준 사본(tools/selstack 원본에서 결과 경로·패키지 이름만 치환, 계산 동일).
# 신규(2026-12-02): 데이터셋 공통 선택 스택(사용자 12-02 17시 승인: NAVSIM 선택 스택 유지 + nuScenes·B2D 에 같은 형태로 적용).
"""데이터셋 공통 선택 스택의 계산부. 데이터셋은 '자료 D 와 라벨'만 바꾼다(어댑터 tools/selstack/adapters/*).
단계(배포 경로, 인과 순차 — 사슬을 시각 순으로 훑고 t 의 선택은 t−1 에서 '이 스택이 실제로 고른' 후보에만 의존):
  ① 안전 필터(규칙 A): 후보별 실패 확률 p (n,K,H) — 학습된 안전 헤드(입력 = 계획 질의 feat·궤적·거부 표시, 라벨 = 데이터셋 안전 실패
     NAVSIM NC/DAC/TTC · nuScenes GT 상자 충돌 · B2D 충돌/차로 이탈) → 위험 r = 1 − Π(1 − p).
     top(상류 선택)의 r < τ 면 유지, 아니면 {¬veto ∧ r ≤ r_top − δ} 중 점수 최대.
  ② EC 일관성(A_then_pen): 직전 실제 선택 대비 EC 실패 확률 벌점(운동학 쌍 특징 GBDT) λ·pen 을 규칙 A 가 받아들이는 집합 안에서만 적용.
  ③ 교체 판정기: 후보 m 마다 ĝ(m) = S(m) − S(c) 회귀(GBDT 묶음), max ĝ > θ 이고 위험 상한(riskcap) 안이면 교체.
     S = 데이터셋 token 지표(NAVSIM EPDMS, nuScenes −(L2 + κ·충돌), B2D −(충돌·이탈·진행 조합)).
  ④ 에이전트 기하 판정기 = ③ 의 특징에 모델 자신의 예측 상자·운동 예측 × 후보 기하(af, tools/selstack/geom.ag_features)와
     지도(mf)·교사 답(lf) 묶음을 더한 판.
이 파일의 함수는 tools/navsim/epdms92/fastsw.py·stage2_lib.feats2·epdms92_lang/lang_lib.feats3·epdms90/switch_lib 의
K(후보 수) 일반화판이다. K = 16 에서 NAVSIM 원본과 비트 동일해야 한다(tools/selstack/parity_navsim.py 가 단언).
"""
import hashlib

import numpy as np

GROUPS = ("risk", "score", "len", "traj", "ego", "ecpen", "feat")
# 추가 특징 묶음의 열 순서(원본 feats2 → map, feats3 → LANG_KEYS 순서 lang, langS, ag). 키 = D 의 배열 이름.
BLOCKS = (("map", "mf"), ("lang", "lf"), ("langS", "lfS"), ("ag", "af"))


def fold_of(log, k=2, salt="fold:"):
    return int.from_bytes(hashlib.sha256((salt + log).encode()).digest()[:8], "big") % k


def risk_of(p):
    return 1.0 - np.prod(1.0 - p, -1)


def positions(d):
    pos = np.zeros(len(d["prev"]), int)
    for i, pv in enumerate(d["prev"]):
        pos[i] = 0 if pv < 0 else pos[pv] + 1
    return pos


def prep(d, p, pca=None):
    fe = d["feat"].astype(np.float32)
    fn = fe / np.maximum(np.linalg.norm(fe, axis=-1, keepdims=True), 1e-6)
    return dict(gram=np.einsum("nkd,nmd->nkm", fn, fn), fproj=fe @ pca if pca is not None else None,
                rr=np.argsort(np.argsort(-d["resc"], 1), 1).astype(np.float64),
                ev=np.hypot(d["ego"][:, 3], d["ego"][:, 4]), ea=np.hypot(d["ego"][:, 5], d["ego"][:, 6]),
                r=1 - np.prod(1 - p, -1))


def ctx_block(d, p, P, idx, tau_ctx=0.2):
    """token 안 순위·합의 특징(c 와 무관). K 일반화: 순위 정규화 /(K−1)."""
    B = len(idx)
    K = d["resc"].shape[1]
    r = P["r"][idx]; veto = d["veto"][idx]; L = d["L"][idx]; tr = d["traj"][idx]; resc = d["resc"][idx]
    rv = np.where(veto, np.inf, r)
    rmin = rv.min(1, keepdims=True); rmin = np.where(np.isfinite(rmin), rmin, r.min(1, keepdims=True))
    rrank = np.argsort(np.argsort(rv, 1), 1) / float(K - 1)
    nlow = (~veto & (r < tau_ctx)).sum(1, keepdims=True).astype(float)
    nnv = (~veto).sum(1, keepdims=True).astype(float)
    Lmax = L.max(1, keepdims=True)
    Lrank = np.argsort(np.argsort(-L, 1), 1) / float(K - 1)
    Dm = np.linalg.norm(tr[:, :, None] - tr[:, None], axis=-1)
    dens = (Dm < 1.0).sum(2).astype(float)
    mean_d = Dm.mean(2)
    top = d["sel"][idx]
    d_top = Dm[np.arange(B), :, top]
    lse = resc.max(1, keepdims=True) + np.log(np.exp(resc - resc.max(1, keepdims=True)).sum(1, keepdims=True))
    prank = np.argsort(np.argsort(p[idx], 1), 1) / float(K - 1)
    pmin = p[idx].min(1, keepdims=True)
    cols = [r - rmin, rrank, np.repeat(nlow, K, 1), np.repeat(nnv, K, 1), L / np.maximum(Lmax, 1.0), np.repeat(Lmax, K, 1), Lrank,
            dens, mean_d, d_top, resc - lse]
    out = np.stack(cols, -1)
    return np.concatenate([out, prank, p[idx] - pmin], -1)


def feats(d, p, P, idx, c, pen, groups=GROUPS):
    """(B,K,D) 판정기 특징. 열 순서 = fastsw.feats(기본 묶음) → BLOCKS(map, lang, langS, ag) 각 [x, x − x_c]."""
    B = len(idx); ar = np.arange(B)
    K = d["resc"].shape[1]
    one = lambda v: np.repeat(np.asarray(v, np.float64).reshape(B, 1, -1), K, 1)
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
                 (raw - raw.max(1, keepdims=True))[..., None], rr[..., None], one(rr[ar, c]), (np.arange(K)[None] == d["sel"][idx][:, None])[..., None]]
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
    if "featcos" in groups:
        cols += [P["gram"][idx][ar, :, c][..., None]]
    if "ctx" in groups:
        cols += [ctx_block(d, p, P, idx)]
    base = np.concatenate([np.asarray(x, np.float64) for x in cols], -1).astype(np.float32)
    extra = []
    for g, key in BLOCKS:
        if g in groups:
            x = d[key][idx]
            if g == "map":   # 원본 feats2: float32 변환 뒤 차(map) / feats3: 원 dtype 차 뒤 float32(lang·ag)
                extra += [x.astype(np.float32), (x - x[ar, c][:, None]).astype(np.float32)]
            else:
                extra += [x.astype(np.float32), (x - x[ar, c][:, None]).astype(np.float32)]
    return base if not extra else np.concatenate([base] + extra, -1)


def ec_select_vec(d, idx, risk, tau, delta, pen, lam):
    """① 규칙 A + ② EC 벌점(A_then_pen). pen (B,K) NaN 행 = 직전 없음."""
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
    cc = np.argmax(np.where(Cm, score, -np.inf), 1)
    return np.where(has, cc, s)


def sequential(d, risk, p, P, rule, ec_pen, lam, model=None, theta=np.inf, groups=GROUPS, restrict="riskcap", pos=None, return_c=False, rho=None):
    """①→②→③/④ 인과 순차 선택. ec_pen (n,K_prev,K) = 직전 후보 j 기준 현재 후보 EC 실패 확률(직전 없음 NaN).
    수정(2026-12-03): rho(기본 None = 기존과 같음) — 교체 후보 m 의 위험이 r(c) + rho 를 넘으면 교체 금지(안전 필터 τ 를 끈 경우에도 작동하는 위험 여유).
    nuScenes v2 판정에서 τ = 끔(1.01) 이면 riskcap 상한 max(r_c, τ) 가 1.01 이 되어 교체 위험 제약이 사라짐을 확인 → v3 사전 등록 격자."""
    tau, delta = rule["params"]["tau"], rule["params"]["delta"]
    n, K = d["resc"].shape
    pos = positions(d) if pos is None else pos
    pick = np.zeros(n, int); cc = np.zeros(n, int)
    for k in range(pos.max() + 1):
        idx = np.where(pos == k)[0]
        B = len(idx); ar = np.arange(B)
        pen = np.full((B, K), np.nan) if k == 0 else ec_pen[idx, pick[d["prev"][idx]]]
        c = ec_select_vec(d, idx, risk, tau, delta, pen, lam)
        pick[idx] = c; cc[idx] = c
        if model is None:
            continue
        X = feats(d, p, P, idx, c, pen, groups)
        g = model.predict(X.reshape(B * K, -1)).reshape(B, K)
        g[ar, c] = -np.inf
        g[d["veto"][idx]] = -np.inf
        if restrict == "riskcap":
            r = risk[idx]
            g[r > np.maximum(r[ar, c], tau)[:, None]] = -np.inf
        if rho is not None:
            r = risk[idx]
            g[r > (r[ar, c] + rho)[:, None]] = -np.inf
        m = np.argmax(g, 1)
        ok = np.isfinite(g[ar, m]) & (g[ar, m] > theta)
        pick[idx[ok]] = m[ok]
    return (pick, cc) if return_c else pick


def token_S(d, S0, S1, Sn, pick):
    """직전 실제 선택 pick[prev] 고정 token 지표 (n,K). S0 (n,K) 직전 없음, S1/Sn: 직전 있을 때 EC 통과·실패 값,
    EC (n,K,K_prev) 는 d['EC']. NAVSIM: S0 = /14 식, S1 = EC 1 의 /16 식, Sn = EC 0 의 /16 식. EC 를 지표에 안 쓰는 데이터셋은 S1 = Sn = S0."""
    n, K = S0.shape
    S = np.empty((n, K))
    for i in range(n):
        pv = d["prev"][i]
        S[i] = S0[i] if pv < 0 else np.where(d["EC"][i, :, pick[pv]] > 0.5, S1[i], Sn[i])
    return S


def train_rows(d, p, P, base, ec_pen, S, rows, groups):
    """행 = token i ∈ rows × (m ≠ c, ¬veto), 라벨 S(m) − S(c)(직전 c 고정 S)."""
    K = d["resc"].shape[1]
    rows = np.asarray(rows)
    pv = d["prev"][rows]
    pen = np.where((pv >= 0)[:, None], ec_pen[rows, base[np.maximum(pv, 0)]], np.nan)
    X = feats(d, p, P, rows, base[rows], pen, groups)
    m = (np.arange(K)[None] != base[rows][:, None]) & ~d["veto"][rows]
    y = S[rows] - S[rows, base[rows]][:, None]
    g = np.repeat(rows[:, None], K, 1)
    return X[m], y[m], g[m]


class Bag:
    """로그(장면) 단위 부트스트랩 B 개 GBDT 회귀 평균. (switch_lib.Bag 과 같은 predict)"""

    def __init__(self, models):
        self.models = models

    def predict(self, X):
        return np.mean([m.predict(X) for m in self.models], 0)


def fit_bag(X, y, groups, B=5, seed=0, max_iter=400, lr=0.05, leaves=63):
    """판정기 설정 = NAVSIM tune_ag(GBDT 잎 63·400 반복·lr 0.05·bag 5, l2 1.0)."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    r = np.random.default_rng(seed)
    ug, inv = np.unique(groups, return_inverse=True)
    ms = []
    for b in range(B):
        w = np.bincount(r.integers(0, len(ug), len(ug)), minlength=len(ug))[inv]
        keep = np.repeat(np.arange(len(y)), w)
        m = HistGradientBoostingRegressor(max_iter=max_iter, learning_rate=lr, max_leaf_nodes=leaves, l2_regularization=1.0, random_state=seed + b)
        ms.append(m.fit(X[keep], y[keep]))
    return Bag(ms)
