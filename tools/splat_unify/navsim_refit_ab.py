# 신규(2026-12-02): NAVSIM splat 통일 — 안전 헤드 입력 두 갈래 A/B(사전 등록 부록 docs/splat_unify_navsim_prereg_20261202_addendum_ab.md).
"""A = 거부 열 0(원 등록, navsim_refit.py 헤드), B = 거부 열 자리에 splatP. tools/splat_unify/navsim_refit.py 는 무수정(가져다 씀).
명령
  select : tune 로그 2 겹 OOF 로 A·B EPDMS(3 시드) → ab_select.json(부록 §2 규칙으로 갈래 고름). B 의 겹별 OOF 헤드 위험은 ab_oofB_s{s}.npz
  fit    : 고른 갈래만 배포 학습 — A: navsim_refit.cmd_fit 그대로(models.pkl), B: tune 전체 헤드 headsB_s{s}/heads.pt + OOF 위험 행 판정기(models.pkl)
  judge  : 고른 갈래로 held2 1 회(judge.json 1 개, 있으면 거부)
"""
import argparse
import hashlib
import json
import os
import pickle  # 신뢰 자료: 저장소 자체 산출
import sys
import time

import numpy as np
import torch
import torch.nn.functional as Fn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import navsim_refit as N  # noqa: E402
from navsim_refit import K, FS, T, LL, E, SL, OUT, SEEDS, VARIANT, THETA  # noqa: E402
import common as C  # noqa: E402  (tools/navsim/safety_scorer/common.py)
import train_heads as TH  # noqa: E402

ADD = os.path.join(N.ROOT, "docs/splat_unify_navsim_prereg_20261202_addendum_ab.md")
ADD_SHA = os.path.join(N.ROOT, "results/splat_unify_20261202/navsim_prereg_addendum_ab.sha256")
SEL = os.path.join(OUT, "ab_select.json")
KF = 2


def check_add():
    N.check_prereg()
    want = open(ADD_SHA).read().split()[0]
    got = hashlib.sha256(open(ADD, "rb").read()).hexdigest()
    if got != want:
        raise SystemExit(f"부록 해시 불일치 {got} ≠ {want}")


def headsB_path(s):
    return os.path.join(OUT, f"headsB_s{s}", "heads.pt")


def view_B(d2):
    """헤드 입력 전용 보기: 거부 열 = splatP(선택 규칙의 veto 는 d2 그대로 False)."""
    v = dict(d2); v["veto"] = d2["splatP"].astype(np.float32); return v


def train_heads_mem(d, rows, seed, hyper):
    """train_heads.main 과 같은 학습·온도 보정(자료만 메모리, 거부 열 = d['veto'] 실수)."""
    torch.set_num_threads(12); torch.manual_seed(seed); np.random.seed(seed)
    torch.use_deterministic_algorithms(True)
    sub = {k: v[rows] for k, v in d.items() if isinstance(v, np.ndarray) and len(v) == len(d["tokens"])}
    y = C.labels(sub)
    cm = TH.calib_mask(sub["tokens"])
    tr = {k: v[~cm] for k, v in sub.items()}; ca = {k: v[cm] for k, v in sub.items()}
    ytr, yca = y[~cm], y[cm]
    if cm.sum() < 100:
        raise RuntimeError(f"보정 분할 {cm.sum()} < 100")
    Q = torch.from_numpy(tr["feat"].reshape(-1, 256).astype(np.float32))
    TT = torch.from_numpy(tr["traj"].reshape(-1, 16).astype(np.float32))
    V = torch.from_numpy(tr["veto"].reshape(-1).astype(np.float32))
    Y = torch.from_numpy(ytr.reshape(-1, len(C.HEADS)))
    X = torch.from_numpy(C.extra_features(tr).reshape(-1, C.N_EXTRA))
    model = C.SafetyHeads(n_extra=C.N_EXTRA)
    opt = torch.optim.AdamW(model.parameters(), lr=hyper["lr"], weight_decay=hyper["wd"])
    n = len(Q); steps = hyper["epochs"] * ((n + hyper["batch"] - 1) // hyper["batch"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    g = torch.Generator().manual_seed(seed)
    for ep in range(hyper["epochs"]):
        model.train(); perm = torch.randperm(n, generator=g)
        for i in range(0, n, hyper["batch"]):
            b = perm[i:i + hyper["batch"]]
            loss = Fn.binary_cross_entropy_with_logits(model(Q[b], TT[b], V[b], X[b]), Y[b])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
    zc = C.predict_logits(model, ca)
    temps, rep = {}, {}
    for h, name in enumerate(C.HEADS):
        z, yy = zc[..., h].ravel(), yca[..., h].ravel()
        losses = [TH.nll(z / t, yy) for t in TH.T_GRID]
        temps[name] = float(TH.T_GRID[int(np.argmin(losses))])
        rep[name] = dict(calib_auc=C.auc(yy, z), temperature=temps[name])
    return model, temps, rep


def predict_p(model, temps, d):
    z = C.predict_logits(model, d)
    Tm = np.array([temps[h] for h in C.HEADS])
    p = 1 / (1 + np.exp(-z / Tm))
    return p


def hyper_of(s):
    ck = torch.load(os.path.join(N.TS.HEADS[s], "heads_x", "heads.pt"), map_location="cpu", weights_only=True)
    assert int(ck["n_extra"]) == C.N_EXTRA
    return dict(epochs=ck["epochs"], lr=ck["lr"], wd=ck["wd"], batch=ck["batch"], seed=ck["seed"])


def load_seed(s, ec_model):
    d, d2, EC, riskA, pA, pen, rule = N.load_tune_splat(s, ec_model)
    for k in ("sub", "L", "raw", "feat", "traj"):
        assert k in d2, k
    fold = np.array([SL.fold_of(lg, KF) for lg in d2["log"]])
    return dict(d=d2, d_box=d, EC=EC, pA=pA, pen=pen, rule=rule, fold=fold, pos=FS.positions(d2))


def oof_B(X, s):
    """B 헤드 로그 2 겹 OOF 확률(겹 밖 tune 으로 학습)."""
    f = os.path.join(OUT, f"ab_oofB_s{s}.npz")
    if os.path.exists(f):
        z = np.load(f); assert np.array_equal(z["tokens"], X["d"]["tokens"]); return z["p"], json.loads(str(z["rep"]))
    vB = view_B(X["d"]); p = np.full(X["pA"].shape, np.nan); reps = {}
    for k in range(KF):
        tr = np.where(X["fold"] != k)[0]; te = X["fold"] == k
        m, temps, rep = train_heads_mem(vB, tr, hyper_of(s)["seed"], hyper_of(s))
        sub = {kk: v[te] for kk, v in vB.items() if isinstance(v, np.ndarray) and len(v) == len(vB["tokens"])}
        p[te] = predict_p(m, temps, sub); reps[k] = rep
        print(f"[B 헤드 OOF s{s}] 겹 {k} {rep}", flush=True)
    assert np.isfinite(p).all()
    np.savez(f, p=p, tokens=X["d"]["tokens"], rep=json.dumps(reps))
    return p, reps


def oof_picks(S, arm, lam, gs, kw):
    """부록 §2: 겹 밖 행(3 시드 묶음)으로 판정기 → 겹 k 인과 순차 선택(tune_ag 와 같은 subview·riskcap)."""
    picks = {s: np.zeros(len(S[s]["d"]["tokens"]), int) for s in SEEDS}
    for k in range(KF):
        parts = []
        for s in SEEDS:
            X = S[s]; p = X["p" + arm]; risk = 1 - np.prod(1 - p, -1)
            base = LL.sequential3(X["d"], risk, p, None, X["rule"], X["pen"], lam, pos=X["pos"])
            X["base" + arm] = base
            tr = np.where(X["fold"] != k)[0]
            Xm, y, g = LL.train_rows3(X["d"], p, FS.prep(X["d"], p, None), base, X["pen"], X["EC"], tr, gs)
            parts.append((Xm, y, X["d"]["log"][g]))
        mdl = SL.fit_bag(np.concatenate([q[0] for q in parts]), np.concatenate([q[1] for q in parts]), np.concatenate([q[2] for q in parts]), B=5, **kw)
        for s in SEEDS:
            X = S[s]; p = X["p" + arm]; risk = 1 - np.prod(1 - p, -1); te = X["fold"] == k
            sub, psub, rsub = T.subview(dict(d=X["d"], base=X["base" + arm]), te, p, risk)
            picks[s][te] = LL.sequential3(sub, rsub, psub, FS.prep(sub, psub, None), X["rule"], X["pen"][te], lam, mdl, THETA, gs, "riskcap",
                                          pos=FS.positions(sub))
        print(f"[OOF {arm}] 겹 {k} 끝", flush=True)
    return picks


def cmd_select():
    if os.path.exists(SEL):
        raise SystemExit("ab_select.json 있음")
    check_add()
    gs = tuple(T.VARIANTS[VARIANT]["groups"]); kw = dict(max_iter=T.H["max_iter"], lr=T.H["lr"], leaves=T.H["leaves"])
    ec_model, lam = K.ec_model_lam()
    S = {}; t0 = time.time()
    for s in SEEDS:
        S[s] = load_seed(s, ec_model)
        S[s]["pB"], _ = oof_B(S[s], s)
        print(f"[select s{s}] 적재·B OOF 헤드 ({time.time() - t0:.0f}s)", flush=True)
    for s in SEEDS[1:]:
        assert np.array_equal(S[s]["d"]["tokens"], S[0]["d"]["tokens"])
    rep = dict(seeds={}, time=None)
    PK = {arm: oof_picks(S, arm, lam, gs, kw) for arm in ("A", "B")}
    dl = []
    for s in SEEDS:
        X = S[s]; r = {}
        for arm in ("A", "B"):
            o, e, _ = E.evaluate(X["d"], PK[arm][s], X["EC"]); r[arm] = o
            yA = C.labels(X["d"])
            pp = X["p" + arm]
            r[f"auc_{arm}"] = {h: C.auc(yA[..., i].ravel(), pp[..., i].ravel()) for i, h in enumerate(C.HEADS)}
        r["delta"] = r["B"]["epdms"] - r["A"]["epdms"]; dl.append(r["delta"])
        rep["seeds"][f"s{s}"] = r
        print(f"[select s{s}] A {r['A']['epdms']:.3f} B {r['B']['epdms']:.3f} Δ {r['delta']:+.3f}", flush=True)
    dl = np.array(dl)
    choose = "B" if (dl.mean() > 0 and (dl > 0).sum() >= 2) else "A"
    rep.update(delta=dl.tolist(), delta_mean=float(dl.mean()), chosen=choose, time=time.strftime("%F %T"),
               rule="부록 §2: 3 시드 평균 Δ(B−A) > 0 이고 둘 이상 시드 Δ>0 이면 B, 아니면 A")
    json.dump(rep, open(SEL, "w"), indent=1, ensure_ascii=False)
    print(f"[select] Δ {dl.round(3)} 평균 {dl.mean():+.3f} → 갈래 {choose}", flush=True)


def chosen():
    return json.load(open(SEL))["chosen"]


def cmd_fit():
    check_add()
    arm = chosen()
    if arm == "A":
        return N.cmd_fit()
    out_p = os.path.join(OUT, "models.pkl")
    if os.path.exists(out_p):
        raise SystemExit(f"{out_p} 있음")
    gs = tuple(T.VARIANTS[VARIANT]["groups"]); kw = dict(max_iter=T.H["max_iter"], lr=T.H["lr"], leaves=T.H["leaves"])
    ec_model, lam = K.ec_model_lam()
    rows = []; info = {}; t0 = time.time()
    for s in SEEDS:
        X = load_seed(s, ec_model)
        if not os.path.exists(headsB_path(s)):
            hy = hyper_of(s)
            m, temps, rep = train_heads_mem(view_B(X["d"]), np.arange(len(X["d"]["tokens"])), hy["seed"], hy)
            os.makedirs(os.path.dirname(headsB_path(s)), exist_ok=True)
            torch.save(dict(state_dict=m.state_dict(), temperatures=temps, heads=list(C.HEADS), n_extra=C.N_EXTRA, input="veto 열 = splatP",
                            trained_on="tune ext 전체", report=rep, **hy), headsB_path(s))
            print(f"[fit B s{s}] 배포 헤드 {rep}", flush=True)
        pB, _ = oof_B(X, s)   # 판정기 학습 행 = OOF 헤드 위험(부록 §1)
        risk = 1 - np.prod(1 - pB, -1)
        base = LL.sequential3(X["d"], risk, pB, None, X["rule"], X["pen"], lam)
        Xm, y, g = LL.train_rows3(X["d"], pB, FS.prep(X["d"], pB, None), base, X["pen"], X["EC"], np.arange(len(X["d"]["prev"])), gs)
        rows.append((Xm, y, X["d"]["log"][g])); info[s] = dict(rows=int(len(y)))
        print(f"[fit B s{s}] 학습 행 {len(y)} ({time.time() - t0:.0f}s)", flush=True)
        del X
    m = SL.fit_bag(np.concatenate([q[0] for q in rows]), np.concatenate([q[1] for q in rows]), np.concatenate([q[2] for q in rows]), B=5, **kw)
    pickle.dump(dict(model=m, variant=VARIANT, theta=THETA, groups=list(gs), lam_splat=N.LAM, arm="B", heads={s: headsB_path(s) for s in SEEDS},
                     info=info, trained_on="navtrain tune ext 전체(3 시드 행 묶음), splat 보기, 헤드 위험 = 로그 2 겹 OOF"), open(out_p, "wb"))
    print(f"[fit B] 저장 {out_p}", flush=True)


def safety_risk_arm(d2, s, arm):
    if arm == "A":
        return E.safety_risk(d2, N.heads_path(s))
    ck = torch.load(headsB_path(s), map_location="cpu", weights_only=True)
    m = C.SafetyHeads(n_extra=int(ck["n_extra"])); m.load_state_dict(ck["state_dict"])
    p = predict_p(m, ck["temperatures"], view_B(d2))
    return 1 - np.prod(1 - p, -1), p


def cmd_judge():
    check_add()
    arm = chosen()
    new = pickle.load(open(os.path.join(OUT, "models.pkl"), "rb"))
    assert new.get("arm", "A") == arm
    orig = E.safety_risk
    # navsim_refit.cmd_judge 의 새 헤드 위험 계산(E.safety_risk(d2, heads_path(s)))만 갈래별로 바꾼다. 현 최종(cur)은 원 heads_x 경로 그대로.
    def sr(d, path):
        for s in SEEDS:
            if path == N.heads_path(s):
                return safety_risk_arm(d, s, arm)
        return orig(d, path)
    E.safety_risk = sr
    N.E.safety_risk = sr
    N.cmd_judge()
    jp = os.path.join(OUT, "judge.json")
    R = json.load(open(jp)); R["arm"] = arm; R["addendum_sha256"] = open(ADD_SHA).read().split()[0]
    json.dump(R, open(jp, "w"), indent=1, ensure_ascii=False)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["select", "fit", "judge"])
    a = ap.parse_args()
    {"select": cmd_select, "fit": cmd_fit, "judge": cmd_judge}[a.cmd]()


if __name__ == "__main__":
    main()
