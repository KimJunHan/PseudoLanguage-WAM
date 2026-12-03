# 신규 사본(2026-12-03 22시대): tools/teacher_geom_calib/methods.py 무수정 복사 — v4H reghead 입력용 보정(사전 등록 c2_final_v4h 추가 등록 A1). 경로는 같은 폴더 tgc_common.py 가 정한다.
# 신규(2026-12-01): 방법 A(확신도·위치 보정)·B(속도 결합)의 적합/적용 함수. 교차 측정(crossval.py)·최종(final.py) 공용.
#   적합 함수만 GT 열(g2*, g4*, m2)을 읽는다. 적용 함수는 교사 출력 특징만 쓴다.
import numpy as np
import pandas as pd

import tgc_common as G

CLS = G.DET
TTC = ["lt2", "2_4", "4_6", "safe", "na"]
GROUPS = ["veh", "ped", "cyc", "stat"]


# ------------------------------------------------------------------ B 속도 성분
def components(S, trk=None):
    """칸별 속도 성분(라이다 축, (n,2)). txt: na → 0, f1: 1 s 변위(nan → 0), ff: (d1+2d2+3d3)/14, tr: 궤적(없으면 nan)."""
    txt = np.nan_to_num(S[["tvx", "tvy"]].to_numpy(float))
    f = [np.nan_to_num(S[[f"f{k}x", f"f{k}y"]].to_numpy(float)) for k in (1, 2, 3)]
    C = dict(txt=txt, f1=f[0], ff=(f[0] + 2 * f[1] + 3 * f[2]) / 14.0)
    if trk is not None:
        C["tr"] = np.stack([trk["vx"], trk["vy"]], 1)
        C["npts"] = trk["n_pts"]
    return C


def _bucket(S, C, use_tr):
    g = S.name.map(G.CLS_GROUP).to_numpy()
    if not use_tr:
        return g, np.zeros(len(S), int)
    n = C["npts"]
    return g, np.where(n >= 3, 2, np.where(n == 2, 1, 0))


def _design(C, tb, use_tr):
    keys = ["txt", "f1", "ff"] + (["tr"] if use_tr and tb > 0 else [])
    return keys


def text_moving(S):
    return (S.motion == "moving").to_numpy()


def fit_fusion_gated(S, C, use_tr, ridge=1e-3):
    """§8 추가(train 교차 결과를 본 뒤): 이동/정지 판정은 교사 운동 칸 그대로, 결합 가중은 텍스트 '이동' 칸에서만 적합. 정지 스냅 없음."""
    m = text_moving(S)
    mdl = fit_fusion(S[m], {k: v[m] for k, v in C.items()}, use_tr, ridge, taus=(0.0,))
    mdl["gated"] = True
    return mdl


def apply_fusion_gated(S, C, use_tr, model):
    m = text_moving(S)
    v = np.zeros((len(S), 2))
    if m.any():
        v[m] = apply_fusion(S[m], {k: vv[m] for k, vv in C.items()}, use_tr, model)
    return v


def fit_fusion(S, C, use_tr, ridge=1e-3, taus=(0.0, 0.25, 0.5, 0.75)):
    """(클래스 묶음 × 궤적 점 수 구간)별 스칼라 가중 최소제곱 + 정지 스냅 τ. S 는 평가 집합(m2 & GT 속도 유한)."""
    g, b = _bucket(S, C, use_tr)
    gv = S[["g2vx", "g2vy"]].to_numpy(float)
    W = {}
    for tb in sorted(set(b)):
        keys = _design(C, tb, use_tr)
        pooled = None
        for grp in GROUPS:
            m = (g == grp) & (b == tb)
            if m.sum() < 50:
                if pooled is None:
                    mm = b == tb
                    pooled = _ls(C, keys, mm, gv, ridge)
                W[(grp, tb)] = (keys, pooled)
            else:
                W[(grp, tb)] = (keys, _ls(C, keys, m, gv, ridge))
    v = apply_fusion(S, C, use_tr, dict(W=W, tau=0.0))
    nv = ~S.name.isin(G.NO_VEL).to_numpy()
    best = None
    for tau in taus:
        vv = np.where((np.hypot(v[:, 0], v[:, 1]) < tau)[:, None], 0.0, v)
        e = np.mean(np.hypot(vv[nv, 0] - gv[nv, 0], vv[nv, 1] - gv[nv, 1]))
        if best is None or e < best[0]:
            best = (e, tau)
    return dict(W=W, tau=best[1], use_tr=use_tr)


def _ls(C, keys, m, gv, ridge):
    X = np.concatenate([np.stack([C[k][m, 0] for k in keys], 1), np.stack([C[k][m, 1] for k in keys], 1)], 0)
    y = np.concatenate([gv[m, 0], gv[m, 1]])
    A = X.T @ X + ridge * len(y) * np.eye(len(keys))
    return np.linalg.solve(A, X.T @ y)


def apply_fusion(S, C, use_tr, model):
    g, b = _bucket(S, C, use_tr)
    v = np.zeros((len(S), 2))
    for (grp, tb), (keys, w) in model["W"].items():
        m = (g == grp) & (b == tb)
        for k, wk in zip(keys, w):
            v[m] += wk * C[k][m]
    # 적합 때 없던 구간(예: 궤적 구간이 적합 겹에 없음)은 없어야 함 — 있으면 예외(조용히 0 두지 않음)
    seen = np.zeros(len(S), bool)
    for (grp, tb) in model["W"]:
        seen |= (g == grp) & (b == tb)
    if not seen.all():
        raise RuntimeError(f"적합 안 된 구간 {sorted(set(zip(g[~seen], b[~seen])))[:5]}")
    tau = model["tau"]
    return np.where((np.hypot(v[:, 0], v[:, 1]) < tau)[:, None], 0.0, v)


# ------------------------------------------------------------------ A1 확신도
def features(S, trk=None):
    r = np.hypot(S.x, S.y).to_numpy(float)
    X = pd.DataFrame(index=S.index)
    for c in CLS:
        X["c_" + c] = (S.name == c).astype(float)
    X["r"] = r; X["sinb"] = S.x / np.maximum(r, 1e-3); X["cosb"] = S.y / np.maximum(r, 1e-3)
    X["x"] = S.x; X["y"] = S.y; X["slot"] = S.slot; X["n_slots"] = S.n_slots; X["l"] = S.l; X["w"] = S.w
    X["has_head"] = S.has_head.astype(float)
    for m in ("moving", "static", "na"):
        X["mo_" + m] = (S.motion == m).astype(float)
    X["speed"] = S.speed.fillna(0.0)
    for k in (1, 2, 3):
        X[f"d{k}"] = np.hypot(S[f"f{k}x"], S[f"f{k}y"]).fillna(0.0)
    X["txt_f1_gap"] = np.hypot(S.tvx.fillna(0) - S.f1x.fillna(0), S.tvy.fillna(0) - S.f1y.fillna(0))
    for t in TTC:
        X["ttc_" + t] = (S.ttc == t).astype(float)
    X["dup"] = S.dup_dist.clip(upper=30.0)
    X["agree"] = S.agree.fillna(S.agree.median())
    for c in ("day", "rain", "night"):
        X["cond_" + c] = (S.cond == c).astype(float)
    X["boston"] = (S.city == "boston").astype(float)
    X["ego_speed"] = S.ego_speed
    if trk is not None:
        X["n_past"] = trk["n_past"]
        X["has_prev"] = (trk["prev_cost"] >= 0).astype(float)
        X["prev_cost"] = np.where(trk["prev_cost"] >= 0, trk["prev_cost"], 0.0)
        X["trk_rms"] = np.nan_to_num(trk["rms"], nan=0.0); X["has_rms"] = np.isfinite(trk["rms"]).astype(float)
    return X.to_numpy(float), list(X.columns)


def fit_table(S):
    """클래스×거리 구간 라플라스 비율. 적합 겹에 없는 칸(드문 클래스의 먼 구간)은 클래스 비율, 그것도 없으면 전체 비율로 계층 대체."""
    y = S.m2.to_numpy(float); key = S.name + "_" + G.rbin(np.hypot(S.x, S.y)).astype(str)
    d = pd.DataFrame(dict(k=key, y=y)).groupby("k").y.agg(["sum", "count"])
    c = pd.DataFrame(dict(k=S.name, y=y)).groupby("k").y.agg(["sum", "count"])
    return dict(cell=((d["sum"] + 1) / (d["count"] + 2)).to_dict(), cls=((c["sum"] + 1) / (c["count"] + 2)).to_dict(),
                all=float((y.sum() + 1) / (len(y) + 2)))


def apply_table(S, tab):
    key = (S.name + "_" + G.rbin(np.hypot(S.x, S.y)).astype(str)).to_numpy(); nm = S.name.to_numpy()
    return np.array([tab["cell"].get(k, tab["cls"].get(n, tab["all"])) for k, n in zip(key, nm)], float)


def make_clf(kind, hp):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if kind == "logit":
        return make_pipeline(StandardScaler(), LogisticRegression(C=hp["C"], max_iter=3000))
    return HistGradientBoostingClassifier(max_leaf_nodes=hp["leaves"], learning_rate=hp["lr"], max_iter=300, random_state=0)


CLF_GRID = [("logit", dict(C=c)) for c in (0.1, 1.0, 10.0)] + \
           [("hgb", dict(leaves=l, lr=lr)) for l in (15, 31) for lr in (0.05, 0.1)]


# ------------------------------------------------------------------ A2 위치
def radial_frame(x, y):
    r = np.maximum(np.hypot(x, y), 1e-3)
    return x / r, y / r   # 반경 단위벡터 u; 접선 = (−u_y, u_x)


def fit_bias(S, px, py, shrink=20.0):
    """4 m 짝 잔차(GT − 위치)의 반경·접선 평균, 클래스 × 거리 구간, 수축 n/(n+20)."""
    m = S.m4.to_numpy(bool)
    ux, uy = radial_frame(px, py)
    dx = S.g4x.to_numpy(float) - px; dy = S.g4y.to_numpy(float) - py
    rr = dx * ux + dy * uy; tt = -dx * uy + dy * ux
    key = (S.name + "_" + G.rbin(np.hypot(px, py)).astype(str)).to_numpy()
    d = pd.DataFrame(dict(k=key[m], r=rr[m], t=tt[m])).groupby("k").agg(["mean", "count"])
    out = {}
    for k in d.index:
        n = d.loc[k, ("r", "count")]; f = n / (n + shrink)
        out[k] = (float(f * d.loc[k, ("r", "mean")]), float(f * d.loc[k, ("t", "mean")]))
    return out


def apply_bias(S, px, py, bias):
    ux, uy = radial_frame(px, py)
    key = (S.name + "_" + G.rbin(np.hypot(px, py)).astype(str)).to_numpy()
    br = np.array([bias.get(k, (0.0, 0.0))[0] for k in key]); bt = np.array([bias.get(k, (0.0, 0.0))[1] for k in key])
    return px + br * ux - bt * uy, py + br * uy + bt * ux


def rematch_precision(S, F, px, py):
    """보정 위치로 다시 짝(M1 규칙, 2 m). 반환 짝 여부 (n,) bool."""
    fi = F.set_index("token")
    out = np.zeros(len(S), bool)
    S = S.reset_index(drop=True)
    for tok, idx in S.groupby("token").indices.items():
        o = np.sort(idx); sl = S.slot.to_numpy()[o]
        assert (sl == np.arange(len(o))).all()
        m = G.match_frame(np.stack([px[o], py[o]], 1), S.name.to_numpy()[o], fi.at[tok, "gp"], fi.at[tok, "gn"], 2.0)
        for i in m:
            out[o[i]] = True
    return out
