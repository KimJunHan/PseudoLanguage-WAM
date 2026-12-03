# 수정(2026-12-03): 장면 경계 초기화 재기준 사본(tools/selstack 원본에서 결과 경로·패키지 이름만 치환, 계산 동일).
# 신규(2026-12-03): 데이터셋 공통 선택 스택 nuScenes v3 — 사전 등록 docs/selstack_nusc_v3_20261203.md(사용자 기본 승인: 권장안 1 h 무응답).
"""v2(run_nusc_v2.py, 같은 자료·특징 묶음·교사 대조)의 val 판정이 충돌 비열등만 실패(Δcol +0.031 %p > 0.02) → v2 는 재해석하지 않고 새 변형 v3.
원인 확인(train 자료·코드만): v2 선택 τ = 끔(1.01) 이면 판정기 교체 제약 riskcap = max(r_c, τ) 가 1.01 이 되어 교체 위험 제약이 사라진다.
v3 변경(나머지는 v2 그대로):
  - 교체 위험 여유 ρ: 교체 후보 m 은 r(m) ≤ r(c) + ρ 일 때만(core.sequential rho, 기본 None = 이전과 같음). 격자 ρ ∈ {∞, 0.01, 0.001, 0}.
  - 충돌 가중 κ 격자 확대 {3, 10, 30}(v2 는 {0, 1, 3} 에서 상한 3 선택).
  - θ ∈ {0, 0.01, 0.02, 0.05} (+ 판정기 끔 ∞ 공통 1 회).
  - τ = 1.01·λ = 1.0 은 v2 train select(① ② 단계, train 전용) 값으로 고정.
  - 선택 규칙(train 장면 2 겹 OOF, 3 시드): (a) 평균 충돌 ≤ 상류 평균 충돌(여유 0), (b) 시드마다 충돌 ≤ 그 시드 상류 + 0.01 %p,
    (c) 고른 후보의 평균 예측 충돌 위험(겹 밖 학습 안전 헤드, 보정 온도) ≤ 상류 고른 후보의 평균 예측 위험. 가능 집합에서 평균 L2 최소,
    동률이면 ρ 작음 → θ 큼 → κ 큼. 가능 집합이 비면 판정기 끔(θ = ∞).
명령: grid <κ> (κ 별 병렬 실행) / choose / contrast <lang_shuf|lang_off> / judge(val 1 회, judge.json 있으면 거부)
"""
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, ROOT)
from tools.rebaseline_scenereset.selstack import core as K  # noqa: E402
from tools.rebaseline_scenereset.selstack import fit as FT  # noqa: E402
from tools.rebaseline_scenereset.selstack import geom as G  # noqa: E402
from tools.rebaseline_scenereset.selstack import run_nusc_v2 as V2  # noqa: E402  (load_D·sub·metrics·rule·GROUPS·CONTRASTS 재사용)

W = os.path.join(ROOT, "results/rebaseline_scenereset_20261203/selstack_v3")
SEEDS = V2.SEEDS
GROUPS = V2.GROUPS
CONTRASTS = {}   # 수정(2026-12-03): 사용자 결정(~18시) — 교사 섞기·끔 대조 군을 모든 과정에서 제외(동결 뒤 C1/C2/C3 구성요소 절제만). 원본 V2.CONTRASTS
TAU, LAM = 1.01, 1.0
KAPPAS = [3.0, 10.0, 30.0]
RHOS = [None, 0.01, 0.001, 0.0]
THETAS = [0.0, 0.01, 0.02, 0.05]
COL_TOL = 0.0001
NB = 10000


def rk(rho):
    return "inf" if rho is None else repr(float(rho))


def run(Dk, risk, p, P, ec_pen, model=None, theta=np.inf, groups=GROUPS, rho=None):
    return K.sequential(Dk, risk, p, P, V2.rule(TAU), ec_pen, LAM, model, theta, groups, "riskcap", rho=rho)


def build_comp(t0):
    Ds = {s: V2.load_D(s, "train") for s in SEEDS}
    comp = {}
    for s, D in Ds.items():
        for k in range(2):
            trn = np.where(D["fold"] != k)[0]; tst = np.where(D["fold"] == k)[0]
            sh = FT.fit_safety(D, trn[D["ev"][trn]], seed=0)
            Dk = V2.sub(D, tst)
            p = FT.safety_p(sh, D, tst)
            ecm = FT.fit_ec_pen(D, D["F"], D["sel"], trn[D["ev"][trn]])
            pen = G.ec_pen_table(ecm, Dk["F"])
            comp[(s, k)] = dict(Dk=Dk, p=p, risk=K.risk_of(p), pen=pen, P=K.prep(Dk, p), sh=sh, ecm=ecm)
            print(f"  [comp] s{s} 겹 {k}: {time.time() - t0:.0f}s", flush=True)
    return Ds, comp


def evaluate(comp, fn):
    per = []
    for s in SEEDS:
        L = C = R = 0.0; N = 0
        for k in range(2):
            c = comp[(s, k)]; pick = fn(s, k, c)
            ev = np.where(c["Dk"]["ev"])[0]
            L += c["Dk"]["L2w"][ev, pick[ev]].sum(); C += c["Dk"]["Cw"][ev, pick[ev]].sum(); R += c["risk"][ev, pick[ev]].sum(); N += len(ev)
        per.append((L / N, C / N, R / N))
    return dict(L2=float(np.mean([a[0] for a in per])), col=float(np.mean([a[1] for a in per])), risk=float(np.mean([a[2] for a in per])),
                per_seed=[list(map(float, a)) for a in per])


def fit_models(Ds, comp, kap, groups, t0):
    models = {}
    for k in range(2):
        Xs, ys, gs = [], [], []
        for s in SEEDS:
            D = Ds[s]; trn = np.where(D["fold"] != k)[0]
            Dt = V2.sub(D, trn)
            pt = FT.safety_p(comp[(s, k)]["sh"], D, trn); rt = K.risk_of(pt)
            pent = G.ec_pen_table(comp[(s, k)]["ecm"], Dt["F"])
            Pt = K.prep(Dt, pt)
            c0 = run(Dt, rt, pt, Pt, pent)
            ev = np.where(Dt["ev"])[0]
            X, y, g = K.train_rows(Dt, pt, Pt, c0, pent, -(Dt["L2w"] + kap * Dt["Cw"]), ev, groups)
            Xs.append(X); ys.append(y); gs.append(np.array([f"s{s}:{Dt['log'][i]}" for i in g]))
        models[k] = K.fit_bag(np.concatenate(Xs), np.concatenate(ys), np.concatenate(gs), B=5, seed=0)
        print(f"  [judge fit] κ {kap} 겹 {k} 열 {Xs[0].shape[-1]}: {time.time() - t0:.0f}s", flush=True)
    return models


def cmd_grid(kap):
    t0 = time.time()
    Ds, comp = build_comp(t0)
    out = dict(kappa=kap, upstream=evaluate(comp, lambda s, k, c: c["Dk"]["sel"]),
               judge_off=evaluate(comp, lambda s, k, c: run(c["Dk"], c["risk"], c["p"], c["P"], c["pen"])), grid=[])
    models = fit_models(Ds, comp, kap, GROUPS, t0)
    for rho in RHOS:
        for th in THETAS:
            r = evaluate(comp, lambda s, k, c: run(c["Dk"], c["risk"], c["p"], c["P"], c["pen"], models[k], th, GROUPS, rho))
            r.update(kappa=kap, rho=rk(rho), theta=th); out["grid"].append(r)
            print(f"   κ {kap} ρ {rk(rho)} θ {th}: L2 {r['L2']:.4f} col {100 * r['col']:.4f}% risk {r['risk']:.5f}", flush=True)
    out["sec"] = time.time() - t0
    os.makedirs(W, exist_ok=True)
    json.dump(out, open(os.path.join(W, f"grid_k{kap:g}.json"), "w"), indent=1)


def cmd_choose():
    gr = [json.load(open(os.path.join(W, f"grid_k{k:g}.json"))) for k in KAPPAS]
    up = gr[0]["upstream"]
    for g in gr[1:]:
        if abs(g["upstream"]["L2"] - up["L2"]) > 1e-12 or abs(g["upstream"]["risk"] - up["risk"]) > 1e-9:
            raise RuntimeError("κ 별 실행의 상류가 다르다(겹 산출 비결정)")
    rows = [r for g in gr for r in g["grid"]]
    off = dict(gr[0]["judge_off"], kappa=None, rho="inf", theta=float("inf"))

    def feas(r):
        return (r["col"] <= up["col"] and all(r["per_seed"][i][1] <= up["per_seed"][i][1] + COL_TOL for i in range(len(SEEDS)))
                and r["risk"] <= up["risk"])
    for r in rows + [off]:
        r["feasible"] = bool(feas(r))
    F = [r for r in rows if r["feasible"]]
    rho_ord = lambda v: float("inf") if v == "inf" else float(v)  # noqa: E731
    best = min(F, key=lambda r: (r["L2"], rho_ord(r["rho"]), -r["theta"], -r["kappa"])) if F else off
    res = dict(rule="docs/selstack_nusc_v3_20261203.md §2", upstream=up, judge_off=off, grid=rows, choice=dict(
        tau=TAU, delta=V2.DELTA, lam=LAM, kappa=best["kappa"], rho=best["rho"], theta=best["theta"], groups=list(GROUPS)),
        oof_final=dict(L2=best["L2"], col=best["col"], risk=best["risk"], dL2=best["L2"] - up["L2"], dcol=best["col"] - up["col"], per_seed=best["per_seed"]),
        n_feasible=len(F))
    json.dump(res, open(os.path.join(W, "select.json"), "w"), indent=1, default=float)
    print(json.dumps(dict(choice=res["choice"], oof=res["oof_final"], n_feasible=len(F)), default=float), flush=True)


def _rho(v):
    return None if v == "inf" else float(v)


def cmd_contrast(name):
    ch = json.load(open(os.path.join(W, "select.json")))["choice"]
    t0 = time.time()
    out = dict(name=name, choice=ch)
    if np.isfinite(ch["theta"]):
        Ds, comp = build_comp(t0)
        gr = CONTRASTS[name]
        mo = fit_models(Ds, comp, ch["kappa"], gr, t0)
        out.update(evaluate(comp, lambda s, k, c: run(c["Dk"], c["risk"], c["p"], c["P"], c["pen"], mo[k], ch["theta"], gr, _rho(ch["rho"]))))
        out["groups"] = list(gr)
    json.dump(out, open(os.path.join(W, f"contrast_{name}.json"), "w"), indent=1, default=float)
    print(json.dumps(out, default=float), flush=True)


def scene_boot(scenes, delta, seed=0):
    u, inv = np.unique(scenes, return_inverse=True)
    sd = np.bincount(inv, delta, len(u)); sn = np.bincount(inv, None, len(u)); rng = np.random.default_rng(seed)
    bs = np.array([(w * sd).sum() / (w * sn).sum() for w in (np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u)) for _ in range(NB))])
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def cmd_judge():
    jp = os.path.join(W, "judge.json")
    if os.path.exists(jp):
        raise SystemExit("judge.json 이미 있음 — val 은 1 회만")
    ch = json.load(open(os.path.join(W, "select.json")))["choice"]
    t0 = time.time()
    kap, th, rho = ch["kappa"], ch["theta"], _rho(ch["rho"])
    Dtr = {s: V2.load_D(s, "train") for s in SEEDS}
    comps = {}
    rows = {nm: ([], [], []) for nm in ["main"] + list(CONTRASTS)}
    grs = dict(main=GROUPS, **CONTRASTS)
    for s, D in Dtr.items():
        allr = np.arange(len(D["tokens"]))
        sh = FT.fit_safety(D, allr[D["ev"]], seed=0)
        ecm = FT.fit_ec_pen(D, D["F"], D["sel"], allr[D["ev"]])
        comps[s] = (sh, ecm)
        if np.isfinite(th):
            pt = FT.safety_p(sh, D); pent = G.ec_pen_table(ecm, D["F"]); Pt = K.prep(D, pt)
            c0 = run(D, K.risk_of(pt), pt, Pt, pent)
            for nm, gr in grs.items():
                X, y, g = K.train_rows(D, pt, Pt, c0, pent, -(D["L2w"] + kap * D["Cw"]), np.where(D["ev"])[0], gr)
                rows[nm][0].append(X); rows[nm][1].append(y); rows[nm][2].append(np.array([f"s{s}:{D['log'][i]}" for i in g]))
        print(f"  [judge train] s{s}: {time.time() - t0:.0f}s", flush=True)
    models = {nm: K.fit_bag(np.concatenate(v[0]), np.concatenate(v[1]), np.concatenate(v[2]), B=5, seed=0) for nm, v in rows.items()} if np.isfinite(th) else {}
    out = dict(choice=ch, per_seed={}, rule_ref="docs/selstack_nusc_v3_20261203.md §3")
    dl = {}; dattr = {nm: [] for nm in CONTRASTS}; scenes = None; toks0 = None
    for s in SEEDS:
        D = V2.load_D(s, "val")
        sh, ecm = comps[s]
        p = FT.safety_p(sh, D); r = K.risk_of(p); pen = G.ec_pen_table(ecm, D["F"]); P = K.prep(D, p)
        pick = run(D, r, p, P, pen, models.get("main"), th, GROUPS, rho)
        ev = np.where(D["ev"])[0]
        if len(ev) != 5119:
            raise RuntimeError(f"평가 표본 {len(ev)} ≠ 5119")
        if toks0 is None:
            toks0 = D["tokens"][ev]; scenes = D["log"][ev]
        elif not np.array_equal(toks0, D["tokens"][ev]):
            raise RuntimeError("시드별 val 순서 불일치")
        up = V2.metrics(D, D["sel"], ev); st = V2.metrics(D, pick, ev)
        dl[s] = D["L2w"][ev, pick[ev]] - D["L2w"][ev, D["sel"][ev]]
        ps = dict(upstream=dict(L2=up[0], col=up[1]), stack=dict(L2=st[0], col=st[1]), dL2=st[0] - up[0], dcol=st[1] - up[1],
                  boot_dL2_95=scene_boot(scenes, dl[s]), change_rate=float((pick[ev] != D["sel"][ev]).mean()), teacher_contrast={})
        for nm, gr in CONTRASTS.items():
            if nm in models:
                pk2 = run(D, r, p, P, pen, models[nm], th, gr, rho)
                m2 = V2.metrics(D, pk2, ev)
                dattr[nm].append(D["L2w"][ev, pick[ev]] - D["L2w"][ev, pk2[ev]])
                ps["teacher_contrast"][nm] = dict(L2=m2[0], col=m2[1], dL2_real_minus_contrast=st[0] - m2[0], dcol_real_minus_contrast=st[1] - m2[1])
        out["per_seed"][s] = ps
        np.savez(os.path.join(W, f"val_pick_s{s}.npz"), tokens=D["tokens"], pick=pick, sel=D["sel"])
    pv = list(out["per_seed"].values())
    m = dict(upstream_L2=float(np.mean([v["upstream"]["L2"] for v in pv])), stack_L2=float(np.mean([v["stack"]["L2"] for v in pv])),
             upstream_col=float(np.mean([v["upstream"]["col"] for v in pv])), stack_col=float(np.mean([v["stack"]["col"] for v in pv])))
    m["dL2"] = m["stack_L2"] - m["upstream_L2"]; m["dcol"] = m["stack_col"] - m["upstream_col"]
    m["boot_dL2_95_pooled"] = scene_boot(scenes, np.mean([dl[s] for s in SEEDS], 0))
    out["mean"] = m
    out["teacher_attribution"] = {nm: dict(dL2_real_minus_contrast=float(np.mean(dattr[nm])), boot95=scene_boot(scenes, np.mean(dattr[nm], 0)),
                                           attributable=bool(scene_boot(scenes, np.mean(dattr[nm], 0))[1] < 0)) for nm in CONTRASTS if dattr[nm]}
    out["improved"] = bool(m["dL2"] < 0 and m["boot_dL2_95_pooled"][1] < 0)
    out["noninferior_safety"] = bool(m["dcol"] <= 0.0002)
    out["pass"] = bool(out["improved"] and out["noninferior_safety"])
    out["teacher_attributable"] = bool(out["teacher_attribution"] and all(v["attributable"] for v in out["teacher_attribution"].values()))
    out["sec"] = time.time() - t0
    json.dump(out, open(jp, "w"), indent=1, default=float)
    print(json.dumps(out, default=float), flush=True)


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "grid":
        cmd_grid(float(sys.argv[2]))
    elif c == "choose":
        cmd_choose()
    elif c == "contrast":
        cmd_contrast(sys.argv[2])
    elif c == "judge":
        cmd_judge()
    else:
        raise SystemExit(c)
