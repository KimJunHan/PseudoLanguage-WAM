# 신규(2026-11-30): NAVSIM EPDMS ≥ 92 §7 2 단계 공통부 — (1) 예측 지도 특징, (3) EPDMS 정렬 GRPO 새 시드 파이프라인 자료 적재. 기존 소스 무수정.
"""model = "cur"(현재 최종 GRPO 3 시드, 기존 덤프 + mapdump 지도 특징) | "new"(grpo_epdms_20261127 3 시드, grpo/dump 사슬 창 + 새 heads_x).
새 시드 레시피(§7.2 (3)): 안전 헤드 heads_x(train_heads.py --extra, 학습 창 5000–35000), 규칙 A τ0.2 δ0.1 고정, EC 벌점 = 현재 최종과 같은
ec_consistency select_s0 학습 머리(운동학 특징만)·λ, 교체 판정기는 호출자가 같은 코드로 재적합.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common92 as K  # noqa: E402
import fastsw as FS  # noqa: E402
from common92 import E, SL, TS  # noqa: E402
import mapfeat92 as MF  # noqa: E402

W92 = "results/navsim_epdms92_20261127"
ST = os.path.join(W92, "stage2")
CHAINS = os.path.join(TS.W, "chains_ext.npz")
EGO = os.path.join(TS.W, "ego_infos_ext.npz")
RULE_FIXED = {"rule": "A", "params": {"tau": 0.2, "delta": 0.1}}


def new_dirs(seed):
    return [os.path.join(W92, "grpo", "dump", f"s{seed}", n) for n in ("chain_a", "chain_b")]


def map_dirs(model, seed):
    if model == "cur":
        return [os.path.join(W92, "mapdump", f"s{seed}_{n}") for n in ("a", "b")]
    return new_dirs(seed)


def new_heads(seed):
    return os.path.join(W92, "grpo", "dump", f"s{seed}", "heads_x", "heads.pt")


def load_multi_split(dump_dirs, split):
    """SL.load_multi 와 같은 정합 검사를, 분할이 섞인 덤프 폴더(사슬 창 앞/뒤 절반)에서 split token 만 골라 적용한다."""
    C = SL.C
    ch = np.load(CHAINS)
    want = set(ch["tokens"][ch["split"] == split].astype(str))
    parts, md, sc = [], [], []
    for dd in dump_dirs:
        x = C.load_dir(dd)
        keep = np.array([t in want for t in x["tokens"]])
        parts.append({k: v[keep] for k, v in x.items()})
        m = np.load(os.path.join(dd, "modes.npz")); s = np.load(os.path.join(dd, "score", "scores.npz"))
        if not np.array_equal(s["tokens"], m["tokens"]):
            raise RuntimeError("scores/modes token 불일치")
        md.append({k: m[k][keep] for k in ("poses16", "cmd")})
        sc.append({k: s[k][keep] for k in ("states16", "start_time_s", "log_name", "ego")})
    d = C.concat(parts)
    ci = {t: i for i, t in enumerate(ch["tokens"].astype(str))}
    if len(set(d["tokens"])) != len(d["tokens"]):
        raise RuntimeError("덤프 폴더 사이 token 중복")
    if set(d["tokens"]) != want:
        raise RuntimeError(f"{split}: 덤프 token {len(d['tokens'])} ≠ 사슬 목록 {len(want)}")
    idx = np.array([ci[t] for t in d["tokens"]])
    order = np.lexsort((ch["ts_us"][idx], ch["chain"][idx]))
    out = {k: v[order] for k, v in d.items()}
    cat = lambda key, src: np.concatenate([s[key] for s in src])[order]
    out["poses"] = cat("poses16", md).astype(np.float64)
    out["cmd"] = cat("cmd", md)
    out["states"] = cat("states16", sc)
    out["start"] = cat("start_time_s", sc)
    out["log"] = cat("log_name", sc).astype(str)
    ez = np.load(EGO)
    ei = {t: k for k, t in enumerate(ez["tokens"].astype(str))}
    out["ego"] = ez["ego"][[ei[t] for t in out["tokens"]]]
    dd_ = out["ego"] - cat("ego", sc)
    dd_[:, 2] = (dd_[:, 2] + np.pi) % (2 * np.pi) - np.pi
    lim = np.array([1e-3, 1e-3, 1e-2, 1e-3, 1e-3, 1e-3, 1e-3])
    if (np.abs(dd_).max(0) > lim).any():
        raise RuntimeError(f"infos 자차 값이 지표 캐시와 {np.abs(dd_).max(0)} 다르다")
    idx = idx[order]
    out["chain"] = ch["chain"][idx]
    prev_tok = ch["prev"][idx].astype(str)
    pos = {t: i for i, t in enumerate(out["tokens"])}
    out["prev"] = np.array([pos[p] if p else -1 for p in prev_tok])
    for i, p in enumerate(out["prev"]):
        if p < 0:
            continue
        dt = out["start"][i] - out["start"][p]
        if p != i - 1 or out["log"][p] != out["log"][i] or not 0 < dt <= 0.55:
            raise RuntimeError(f"사슬 정합 위반 {out['tokens'][i]}")
    return out


def attach_map(d, model, seed):
    """d["mf"] (n,16,F). 지도 덤프의 궤적·rescore 가 d 와 비트 동일한지 단언(현재 최종 = 기존 덤프와 같은 모델 출력)."""
    tok, mf, tr, rs = [], [], [], []
    for dd in map_dirs(model, seed):
        z = np.load(os.path.join(dd, "mapfeat.npz")); m = np.load(os.path.join(dd, "modes.npz"))
        assert np.array_equal(z["tokens"], m["tokens"])
        tok.append(z["tokens"].astype(str)); mf.append(z["mf"])
        tr.append(((m["modes16"].astype(np.float32) - SL.C.NORM_OFFSET) / SL.C.NORM_SCALE).reshape(len(m["tokens"]), 16, 16)); rs.append(m["resc16"])
    tok = np.concatenate(tok); ix = {t: i for i, t in enumerate(tok)}
    j = np.array([ix[t] for t in d["tokens"]])
    tr = np.concatenate(tr)[j]; rs = np.concatenate(rs)[j]
    if not (np.array_equal(tr, d["traj"]) and np.array_equal(rs.astype(np.float64), d["resc"])):
        raise RuntimeError(f"{model} s{seed}: 지도 덤프 궤적/rescore 가 판정 자료와 다르다")
    d["mf"] = np.concatenate(mf)[j].astype(np.float64)
    return d


def _smoke_cut(d, nlog):
    keep = np.isin(d["log"], np.unique(d["log"])[:nlog])
    n = len(d["prev"])
    out = {k: (v[keep] if isinstance(v, np.ndarray) and len(v) == n else v) for k, v in d.items()}
    remap = -np.ones(n, int); remap[np.where(keep)[0]] = np.arange(keep.sum())
    out["prev"] = np.where(d["prev"][keep] >= 0, remap[np.maximum(d["prev"][keep], 0)], -1)
    return out


def load(model, seed, split, ec_model, smoke=0):
    """→ d(+mf), EC, risk, p, pen, rule. smoke > 0: 코드 경로 시험 전용(로그 앞 smoke 개, 표 캐시 안 씀)."""
    os.makedirs(os.path.join(ST, "tables"), exist_ok=True)
    if smoke:
        d = _smoke_cut(load_multi_split(new_dirs(seed), split) if model == "new" else
                       SL.load_multi(TS.tune_dirs(seed, "ext"), CHAINS, "tune", EGO), smoke)
        EC, _ = E.pair_tables(d)
        risk, p = E.safety_risk(d, new_heads(seed) if model == "new" else os.path.join(TS.HEADS[seed], "heads_x", "heads.pt"))
        pen = SL.ec_pen_table(ec_model, SL.kin_all(d))
        attach_map(d, model, seed)
        return d, EC, risk, p, pen, RULE_FIXED
    if model == "cur":
        if split == "tune":
            d, EC, risk, p, pen = TS.load_seed(seed, "ext", ec_model)
        else:
            d, EC, risk, p, pen = K.load_held(seed, ec_model)
        rule = TS.rule_of(seed)
        assert rule["params"] == RULE_FIXED["params"]
    else:
        d = load_multi_split(new_dirs(seed), split)
        EC = SL.ec_tables(d, os.path.join(ST, "tables", f"ec_{split}_new_s{seed}.npz"))
        risk, p = E.safety_risk(d, new_heads(seed))
        pf = os.path.join(ST, "tables", f"pen_{split}_new_s{seed}.npz")
        if os.path.exists(pf) and np.array_equal(np.load(pf)["tokens"], d["tokens"]):
            pen = np.load(pf)["pen"]
        else:
            pen = SL.ec_pen_table(ec_model, SL.kin_all(d))
            np.savez(pf, tokens=d["tokens"], pen=pen)
        rule = RULE_FIXED
    attach_map(d, model, seed)
    return d, EC, risk, p, pen, rule


# ------------------------------------------------------------------ 'map' 특징 묶음 + 지도 안전 헤드
def feats2(d, p, P, idx, c, pen, groups):
    base = FS.feats(d, p, P, idx, c, pen, tuple(g for g in groups if g != "map"))
    if "map" not in groups:
        return base
    mf = d["mf"][idx]; ar = np.arange(len(idx))
    return np.concatenate([base, mf.astype(np.float32), (mf - mf[ar, c][:, None]).astype(np.float32)], -1)


def sequential2(d, risk, p, P, rule, ec_pen, lam, model=None, theta=np.inf, groups=FS.GROUPS, restrict="riskcap", pos=None):
    """fastsw.sequential 과 같은 절차(특징만 feats2)."""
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
        X = feats2(d, p, P, idx, c, pen, groups)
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


def train_rows2(d, p, P, base, ec_pen, EC, rows, groups):
    S = SL.token_S(d, EC, base)
    rows = np.asarray(rows)
    pv = d["prev"][rows]
    pen = np.where((pv >= 0)[:, None], ec_pen[rows, base[np.maximum(pv, 0)]], np.nan)
    X = feats2(d, p, P, rows, base[rows], pen, groups)
    m = (np.arange(16)[None] != base[rows][:, None]) & ~d["veto"][rows]
    y = S[rows] - S[rows, base[rows]][:, None]
    g = np.repeat(rows[:, None], 16, 1)
    return X[m], y[m], g[m]


def mhead_X(d, p, P, idx):
    """지도 안전 헤드 입력: fastsw.head_X(c 무관 후보 특징) + 지도 특징."""
    return np.concatenate([FS.head_X(d, p, P, idx), d["mf"][idx].astype(np.float32)], -1)


def fit_mheads(d, p, P, rows, seed=0, max_iter=300):
    from sklearn.ensemble import HistGradientBoostingClassifier
    X = mhead_X(d, p, P, rows).reshape(len(rows) * 16, -1)
    sub = d["sub"][rows].reshape(len(rows) * 16, -1)
    return {nm: HistGradientBoostingClassifier(max_iter=max_iter, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0,
                                               random_state=seed).fit(X, (sub[:, k] < 1).astype(int)) for nm, k in (("dac", 1), ("ddc", 2))}


def pred_mheads(hs, d, p, P, idx):
    """→ p' (B,16,4) = (nc 원래, dac 지도 헤드, ttc 원래, ddc 지도 헤드)."""
    X = mhead_X(d, p, P, idx).reshape(len(idx) * 16, -1)
    dac = hs["dac"].predict_proba(X)[:, 1].reshape(len(idx), 16)
    ddc = hs["ddc"].predict_proba(X)[:, 1].reshape(len(idx), 16)
    q = p[idx]
    return np.stack([q[..., 0], dac, q[..., 2], ddc], -1)


def mheads_table(d, p, P, train_rows, test_rows, log, salt="inner:"):
    """fastsw.stack_table 과 같은 교차 적합: train_rows 는 안쪽 2 겹 바깥 값, test_rows 는 train_rows 전체 학습 값."""
    out = np.full((len(d["prev"]), 16, 4), np.nan)
    inner = np.array([SL.fold_of(lg, 2, salt) for lg in log[train_rows]])
    for j in range(2):
        hs = fit_mheads(d, p, P, train_rows[inner != j])
        out[train_rows[inner == j]] = pred_mheads(hs, d, p, P, train_rows[inner == j])
    hs = fit_mheads(d, p, P, train_rows)
    if len(test_rows):
        out[test_rows] = pred_mheads(hs, d, p, P, test_rows)
    return out, hs
