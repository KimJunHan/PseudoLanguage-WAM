# 신규(2026-11-23): navtest EPDMS ≥ 90 작업 — '현재 선택 → 다른 후보 교체' 학습 판정기의 가능성 측정(navtrain tune 분할, 로그 2 겹 교차 적합만).
# 기존 소스 무수정. CPU 전용. held 분할은 읽지 않는다.
"""현재 최종 선택 c(규칙 A + EC 벌점 선택) 대비 후보 m 으로 바꿀 때의 token EPDMS 변화 g(m) = S(m) − S(c) 를 GBDT 로 예측하고,
max_m ĝ(m) > θ 일 때만 바꾸는 규칙의 tune 교차 적합 이득을 본다(θ 격자). S 는 직전 token 의 현재 선택을 고정한 EC 포함 token EPDMS.
특징(배포 가능한 것만): 안전 헤드 확률 3(m, c, 차), rescore·원시 logit·순위(m, c), 끝점 거리 L(m, c, 비), 거부 표시, 궤적 16(m, m − c),
  자차 속도·가속도·명령, 직전 있음, EC 벌점 예측(m, c), feat16 코사인(m, c), feat16 PCA 16(m − c).
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "ec_consistency"))
import diagnose as D  # noqa: E402
import ec_lib as E  # noqa: E402
import ec_select as ES  # noqa: E402


def pair_features(d, risk_p, pick, ecpen, pca):
    n = len(pick)
    ar = np.arange(n)
    c = pick
    p = risk_p                                         # (n,16,3)
    pc = p[ar, c][:, None]
    resc, raw = d["resc"], d["raw"]
    rr = np.argsort(np.argsort(-resc, 1), 1)
    L = d["L"]; Lc = L[ar, c][:, None]
    tr = d["traj"]; trc = tr[ar, c][:, None]
    fe = d["feat"].astype(np.float32)
    fn = fe / np.maximum(np.linalg.norm(fe, axis=-1, keepdims=True), 1e-6)
    cos = (fn * fn[ar, c][:, None]).sum(-1)
    fd = (fe - fe[ar, c][:, None]).reshape(-1, fe.shape[-1]) @ pca
    ego_v = np.hypot(d["ego"][:, 3], d["ego"][:, 4]); ego_a = np.hypot(d["ego"][:, 5], d["ego"][:, 6])
    rep = lambda x: np.repeat(x[:, None], 16, 1)
    ecm = np.nan_to_num(ecpen, nan=-1.0)
    X = np.concatenate([
        p, np.repeat(pc, 16, 1), p - pc,
        resc[..., None], rep(resc[ar, c])[..., None], (resc - resc[ar, c][:, None])[..., None],
        raw[..., None], (raw - raw[ar, c][:, None])[..., None], rr[..., None], rep(rr[ar, c])[..., None],
        L[..., None], np.repeat(Lc, 16, 1)[..., None], (L / np.maximum(Lc, 1.0))[..., None],
        d["veto"][..., None].astype(float), tr, tr - trc,
        rep(ego_v)[..., None], rep(ego_a)[..., None], rep(d["cmd"].astype(float))[..., None], rep((d["prev"] >= 0).astype(float))[..., None],
        ecm[..., None], rep(ecm[ar, c])[..., None], cos[..., None], fd.reshape(n, 16, -1)], -1)
    return X.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    heads_dir = "results/navsim_safety_scorer_safe_20261117"
    rule = json.load(open(os.path.join(heads_dir, "rule_chosen.json")))
    learned = pickle.load(open(os.path.join(D.ROOT, "select_s0", "learned_head.pkl"), "rb"))["model"]  # 우리가 만든 파일(신뢰 출처)
    d, EC = D.load("tune", "tune_s0")
    risk, p = E.safety_risk(d, os.path.join(heads_dir, "heads_x", "heads.pt"))
    F = ES.kin_all(d)
    rows = np.where(d["prev"] >= 0)[0]
    tab = ES.predict_all(learned, F, rows)
    pick = E.sequential_select(d, risk, rule, lambda i, j: tab[i, j], 10.0, "A_then_pen")
    S, _ = D.token_scores(d, EC, pick)
    n = len(pick); ar = np.arange(n)
    ecpen = np.full((n, 16), np.nan)
    for i in rows:
        ecpen[i] = tab[i, pick[d["prev"][i]]]
    G = S - S[ar, pick][:, None]
    # feat16 PCA: 로그 접힘마다 학습 접힘으로만 적합
    logs = d["log"]
    fold = np.array([ES.E_hash(lg) % 2 for lg in logs])
    from sklearn.ensemble import HistGradientBoostingRegressor
    pred = np.full((n, 16), np.nan)
    for k in (0, 1):
        tr = fold != k
        fe = d["feat"][tr].reshape(-1, 256).astype(np.float32)
        fe = fe - fe.mean(0)
        _, _, Vt = np.linalg.svd(fe[::7], full_matrices=False)
        pca = Vt[:16].T
        X = pair_features(d, p, pick, ecpen, pca)
        Xtr = X[tr].reshape(-1, X.shape[-1]); ytr = G[tr].reshape(-1)
        msk = np.repeat((np.arange(16)[None] != pick[tr][:, None]), 1, 0).reshape(-1)
        m = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0, random_state=0)
        m.fit(Xtr[msk], ytr[msk])
        pred[~tr] = m.predict(X[~tr].reshape(-1, X.shape[-1])).reshape(-1, 16)
        print(f"fold {k} done {time.time() - t0:.0f}s", flush=True)
    pred[ar, pick] = 0.0
    pred = np.where(d["veto"], -np.inf, pred)
    best = pred.argmax(1)
    res = {}
    for th in (0.0, 0.01, 0.02, 0.03, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3):
        new = np.where(pred[ar, best] > th, best, pick)
        res[th] = dict(d_epdms=float((S[ar, new] - S[ar, pick]).mean() * 100), switch=float((new != pick).mean() * 100))
        print(th, res[th], flush=True)
    res["oracle"] = float((S.max(1) - S[ar, pick]).mean() * 100)
    # 교차 적합 예측의 순위 품질: token 안 최선 후보 일치율
    json.dump({str(k): v for k, v in res.items()}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
