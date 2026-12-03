# 수정(2026-12-03): 장면 경계 초기화 재기준 사본(tools/selstack 원본에서 결과 경로·패키지 이름만 치환, 계산 동일).
# 신규(2026-12-02 18:5x): run_nusc.py 의 사본 판(원본은 실행 중이라 무수정) — 사용자 18:2x 승인: nuScenes 판정기 특징 묶음을 NAVSIM 과 같게
#   (pcm_ag_lang = risk score len traj ego ecpen featcos ctx map ag lang). 지도 mf·교사 답 lf 는 adapters/nusc_ctx.py 산출 CTX_s*.npz.
#   사전 등록 docs/selstack_unify_20261202.md §6. 산출 폴더 results/rebaseline_scenereset_20261203/selstack/nusc_v2(기존 nusc/ 의 select·judge 와 분리).
#   교사 대조(절대 규칙): 고른 설정에서 lang → langS(다른 장면 교사 답) 섞기·lang 끔 판정기를 같이 학습해 train OOF·val 에 보고(선택·판정 규칙에는 안 씀).
"""명령
  kin    <seed> <split>  : 운동학 쌍 특징 표 F (geom.kin_all, NAVSIM 과 같은 함수) → F_s{s}_{split}.npy
  select                 : train 만. 장면 2 겹 교차 적합(머리 OOF 와 같은 겹)으로 단계별 선택 → select.json (val 미접근)
  judge                  : select.json 고정값으로 train 전체 학습 → val 1 회 적용·평가 → judge.json(이미 있으면 거부)
상류 선택(sel) = 교사 재선택 머리 G 선택 argmin(l2hat + μ·pcol): train = OOF(head_oof_s*.npz), val = final_s*_G.npz. 점수 resc = −(l2hat + μ·pcol).
라벨: 안전 실패 = 3 s 안 GT 상자 충돌(prep COL, 평가기 single_coll), token 지표 S = −(L2w + κ·Cw)(평가기 가중 표본 기여),
EC = 일반 경유점 EC(nuScenes 평가기에는 EC 항이 없으므로 S 에 넣지 않음 → ② 는 λ 선택으로만 작동).
판정기 특징 묶음 = NAVSIM pcm_ag_lang 에서 nuScenes 기록에 없는 map·lang 을 뺀 것(risk score len traj ego ecpen featcos ctx ag), 3 시드 행 묶음.
"""
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools", "navsim", "teacher_splat_mf"))
from probe_hidden_nusc import fold_of  # noqa: E402  (머리 select 와 같은 장면 겹)
from tools.rebaseline_scenereset.selstack import core as K  # noqa: E402
from tools.rebaseline_scenereset.selstack import fit as FT  # noqa: E402
from tools.rebaseline_scenereset.selstack import geom as G  # noqa: E402
from tools.rebaseline_scenereset.selstack.adapters import nusc as NA  # noqa: E402

WI = NA.OUT                                   # 입력(D·EC·F·머리 OOF·CTX)
W = os.path.join(ROOT, "results/rebaseline_scenereset_20261203/selstack/nusc_v2")   # 산출
RR = NA.RR
SEEDS = (0,)   # 수정(2026-12-03 19:4x): 사용자 지시 "3시드 절대하지마라 한번만" — 재기준은 시드 0 단일 실행. 원본 (0, 1, 2)
GROUPS = ("risk", "score", "len", "traj", "ego", "ecpen", "featcos", "ctx", "map", "ag", "lang")   # NAVSIM 최종 models.pkl groups 와 같은 목록
CONTRASTS = {"lang_shuf": tuple("langS" if g == "lang" else g for g in GROUPS), "lang_off": tuple(g for g in GROUPS if g != "lang")}
TAUS = [0.1, 0.2, 0.3, 0.5, 1.01]          # 1.01 = 안전 필터 끔
DELTA = 0.1
LAMS = [0.0, 1.0, 10.0]
KAPPAS = [0.0, 1.0, 3.0]
THETAS = [0.0, 0.01, 0.02, 0.05, np.inf]   # inf = 판정기 끔
COL_TOL = 0.0001                            # 머리와 같은 규칙: col ≤ 기준 + 0.01 %p 중 L2 최소


def load_D(seed, split):
    D = NA.load(seed, split)
    if split == "train":
        h = np.load(os.path.join(WI, f"head_oof_s{seed}.npz"))
    else:
        h = np.load(os.path.join(RR, f"final_s{seed}_G.npz"))
    ht = h["tokens"].astype(str); hi = {t: i for i, t in enumerate(ht)}
    ix = np.array([hi[t] for t in D["tokens"]])
    sc = -(h["l2hat"][ix].astype(np.float64) + float(h["mu"]) * h["pcol"][ix].astype(np.float64))
    D["resc"] = sc; D["sel"] = np.argmax(sc, 1)
    if not np.array_equal(D["sel"], (h["l2hat"][ix] + float(h["mu"]) * h["pcol"][ix]).argmin(1)):
        raise RuntimeError("상류 선택 재현 불일치")
    D["F"] = np.load(os.path.join(WI, f"F_s{seed}_{split}.npy"))
    cx = np.load(os.path.join(WI, f"CTX_s{seed}_{split}.npz"))
    if not np.array_equal(cx["tokens"], D["tokens"]):
        raise RuntimeError("CTX token 순서 불일치")
    D["mf"], D["lf"], D["lfS"] = cx["mf"], cx["lf"], cx["lfS"]
    D["fold"] = np.array([fold_of(c) for c in D["log"]])
    return D


def metrics(D, pick, rows):
    ar = rows
    return float(D["L2w"][ar, pick[ar]].mean()), float(D["Cw"][ar, pick[ar]].mean())


def rule(tau):
    return dict(rule="A", params=dict(tau=tau, delta=DELTA))


def sub(D, rows):
    """사슬을 끊지 않는 행 부분집합(장면 단위 겹이므로 직전도 같은 겹)."""
    rows = np.asarray(rows); m = {int(r): k for k, r in enumerate(rows)}
    out = {}
    for k, v in D.items():
        out[k] = v[rows] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == len(D["tokens"]) else v
    out["prev"] = np.array([m.get(int(p), -1) if p >= 0 else -1 for p in D["prev"][rows]])
    if ((D["prev"][rows] >= 0) & (out["prev"] < 0)).any():
        raise RuntimeError("겹이 사슬을 끊는다")
    return out


def cmd_kin(seed, split):
    z = np.load(os.path.join(WI, f"D_s{seed}_{split}.npz"))
    D = {k: z[k] for k in ("tokens", "poses", "prev", "ego")}
    D["resc"] = np.zeros(z["raw"].shape)
    F = G.kin_all(D, dt=0.5, sh=1)
    np.save(os.path.join(WI, f"F_s{seed}_{split}.npy"), F)
    print(f"[kin] s{seed} {split} {F.shape}", flush=True)


def stage_run(Dk, risk, p, P, tau, ec_pen, lam, model=None, theta=np.inf, groups=GROUPS):
    return K.sequential(Dk, risk, p, P, rule(tau), ec_pen, lam, model, theta, groups, "riskcap")


def cmd_select():
    t0 = time.time()
    Ds = {s: load_D(s, "train") for s in SEEDS}
    res = dict(rule="단계별(① τ → ② λ → ③ κ·θ), 각 단계 3 시드 OOF(장면 2 겹) 평균 col ≤ 상류(머리) col + 0.01%p 중 평균 L2 최소; "
                    "동률이면 끔 쪽(τ 큼·λ 작음·θ 큼)", stages={})
    # 겹별 학습 산출(안전 헤드·EC 벌점)은 τ·λ 와 무관 → 한 번만
    comp = {}
    for s, D in Ds.items():
        for k in range(2):
            trn = np.where(D["fold"] != k)[0]; tst = np.where(D["fold"] == k)[0]
            sh = FT.fit_safety(D, trn[D["ev"][trn]], seed=0)
            Dk = sub(D, tst)
            p = FT.safety_p(sh, D, tst)
            ecm = FT.fit_ec_pen(D, D["F"], D["sel"], trn[D["ev"][trn]])
            pen = G.ec_pen_table(ecm, Dk["F"])
            comp[(s, k)] = dict(Dk=Dk, p=p, risk=K.risk_of(p), pen=pen, P=K.prep(Dk, p), tst=tst, trn=trn, sh=sh, ecm=ecm)
            print(f"  [comp] s{s} 겹 {k}: 안전 온도 {sh['temps']}, {time.time() - t0:.0f}s", flush=True)

    def evaluate(fn):
        per = []
        for s in SEEDS:
            L = C = 0.0; N = 0
            for k in range(2):
                c = comp[(s, k)]; pick = fn(s, k, c)
                ev = np.where(c["Dk"]["ev"])[0]
                L += c["Dk"]["L2w"][ev, pick[ev]].sum(); C += c["Dk"]["Cw"][ev, pick[ev]].sum(); N += len(ev)
            per.append((L / N, C / N))
        return float(np.mean([a for a, _ in per])), float(np.mean([b for _, b in per])), per

    base = evaluate(lambda s, k, c: c["Dk"]["sel"])
    res["upstream"] = dict(L2=base[0], col=base[1], per_seed=base[2])
    lim = base[1] + COL_TOL

    def choose(rows_, key_off):
        feas = [r for r in rows_ if r["col"] <= lim]
        pool = feas if feas else rows_
        return min(pool, key=(lambda r: (r["L2"],) + key_off(r)) if feas else (lambda r: (r["col"], r["L2"]) + key_off(r)))
    # ① τ (λ 0, 판정기 없음)
    rows1 = []
    for tau in TAUS:
        L, Cc, per = evaluate(lambda s, k, c: stage_run(c["Dk"], c["risk"], c["p"], c["P"], tau, c["pen"], 0.0))
        rows1.append(dict(tau=tau, L2=L, col=Cc, per_seed=per))
    b1 = choose(rows1, lambda r: (-r["tau"],)); res["stages"]["tau"] = dict(grid=rows1, choice=b1)
    tau = b1["tau"]
    # ② λ
    rows2 = []
    for lam in LAMS:
        L, Cc, per = evaluate(lambda s, k, c: stage_run(c["Dk"], c["risk"], c["p"], c["P"], tau, c["pen"], lam))
        rows2.append(dict(lam=lam, L2=L, col=Cc, per_seed=per))
    b2 = choose(rows2, lambda r: (r["lam"],)); res["stages"]["lam"] = dict(grid=rows2, choice=b2)
    lam = b2["lam"]
    # ③ κ·θ: 판정기 = 겹 k 밖(3 시드 행 묶음)으로 학습, 기준 c = ①② 선택(판정기 없음)
    rows3 = []

    def fit_models(kap, groups):
        models = {}
        for k in range(2):
            Xs, ys, gs = [], [], []
            for s in SEEDS:
                D = Ds[s]; trn = np.where(D["fold"] != k)[0]
                Dt = sub(D, trn)
                # 판정기 학습 행의 위험·벌점 = 같은 학습 겹으로 학습한 안전 헤드·EC 벌점의 겹 안 값(NAVSIM 최종 판정기도
                #   tune 전체로 학습한 헤드 출력 위에서 학습 — 같은 방식). 사전 등록 §3.3.
                pt = FT.safety_p(comp[(s, k)]["sh"], D, trn); rt = K.risk_of(pt)
                pent = G.ec_pen_table(comp[(s, k)]["ecm"], Dt["F"])
                Pt = K.prep(Dt, pt)
                c0 = stage_run(Dt, rt, pt, Pt, tau, pent, lam)
                S = -(Dt["L2w"] + kap * Dt["Cw"])
                ev = np.where(Dt["ev"])[0]
                X, y, g = K.train_rows(Dt, pt, Pt, c0, pent, S, ev, groups)
                Xs.append(X); ys.append(y); gs.append(np.array([f"s{s}:{Dt['log'][i]}" for i in g]))
            models[k] = K.fit_bag(np.concatenate(Xs), np.concatenate(ys), np.concatenate(gs), B=5, seed=0)
            print(f"  [judge fit] κ {kap} 겹 {k} 열 {Xs[0].shape[-1]}: 행 {sum(len(y) for y in ys)}, {time.time() - t0:.0f}s", flush=True)
        return models
    for kap in KAPPAS:
        models = fit_models(kap, GROUPS)
        for th in THETAS:
            L, Cc, per = evaluate(lambda s, k, c: stage_run(c["Dk"], c["risk"], c["p"], c["P"], tau, c["pen"], lam, models[k], th))
            rows3.append(dict(kappa=kap, theta=th, L2=L, col=Cc, per_seed=per))
            print(f"   κ {kap} θ {th}: L2 {L:.4f} col {100 * Cc:.4f}%", flush=True)
    b3 = choose(rows3, lambda r: (-r["theta"], r["kappa"])); res["stages"]["judge"] = dict(grid=rows3, choice=b3)
    res["choice"] = dict(tau=tau, delta=DELTA, lam=lam, kappa=b3["kappa"], theta=b3["theta"], groups=list(GROUPS))
    res["oof_final"] = dict(L2=b3["L2"], col=b3["col"], dL2_vs_upstream=b3["L2"] - base[0], dcol_vs_upstream=b3["col"] - base[1],
                            per_seed=b3["per_seed"])
    # 교사 대조(train OOF, 선택에 안 씀): 고른 κ·θ 에서 lang 섞기·끔
    res["teacher_contrast_oof"] = {}
    if np.isfinite(b3["theta"]):
        for nm, gr in CONTRASTS.items():
            mo = fit_models(b3["kappa"], gr)
            L, Cc, per = evaluate(lambda s, k, c: stage_run(c["Dk"], c["risk"], c["p"], c["P"], tau, c["pen"], lam, mo[k], b3["theta"], gr))
            res["teacher_contrast_oof"][nm] = dict(L2=L, col=Cc, per_seed=per, groups=list(gr))
            print(f"   대조 {nm}: L2 {L:.4f} col {100 * Cc:.4f}%", flush=True)
    res["sec"] = time.time() - t0
    os.makedirs(W, exist_ok=True)
    json.dump(res, open(os.path.join(W, "select.json"), "w"), indent=1, default=float)
    print(json.dumps(dict(choice=res["choice"], upstream=res["upstream"]["L2"], oof=res["oof_final"]), default=float), flush=True)


def cmd_judge():
    jp = os.path.join(W, "judge.json")
    if os.path.exists(jp):
        raise SystemExit("judge.json 이미 있음 — val 은 1 회만")
    ch = json.load(open(os.path.join(W, "select.json")))["choice"]
    t0 = time.time()
    tau, lam, kap, th = ch["tau"], ch["lam"], ch["kappa"], ch["theta"]
    Dtr = {s: load_D(s, "train") for s in SEEDS}
    comps = {}
    Xs, ys, gs = [], [], []
    XC = {nm: ([], [], []) for nm in CONTRASTS}
    for s, D in Dtr.items():
        allr = np.arange(len(D["tokens"]))
        sh = FT.fit_safety(D, allr[D["ev"]], seed=0)
        ecm = FT.fit_ec_pen(D, D["F"], D["sel"], allr[D["ev"]])
        comps[s] = (sh, ecm)
        if np.isfinite(th):
            pt = FT.safety_p(sh, D); rt = K.risk_of(pt); pent = G.ec_pen_table(ecm, D["F"]); Pt = K.prep(D, pt)
            c0 = stage_run(D, rt, pt, Pt, tau, pent, lam)
            X, y, g = K.train_rows(D, pt, Pt, c0, pent, -(D["L2w"] + kap * D["Cw"]), np.where(D["ev"])[0], GROUPS)
            Xs.append(X); ys.append(y); gs.append(np.array([f"s{s}:{D['log'][i]}" for i in g]))
            for nm, gr in CONTRASTS.items():
                X2, y2, g2 = K.train_rows(D, pt, Pt, c0, pent, -(D["L2w"] + kap * D["Cw"]), np.where(D["ev"])[0], gr)
                XC[nm][0].append(X2); XC[nm][1].append(y2); XC[nm][2].append(np.array([f"s{s}:{D['log'][i]}" for i in g2]))
    cmodels = {nm: K.fit_bag(np.concatenate(v[0]), np.concatenate(v[1]), np.concatenate(v[2]), B=5, seed=0) for nm, v in XC.items()} if np.isfinite(th) else {}
    model = K.fit_bag(np.concatenate(Xs), np.concatenate(ys), np.concatenate(gs), B=5, seed=0) if np.isfinite(th) else None
    out = dict(choice=ch, per_seed={}, rule_ref="docs/selstack_unify_20261202.md §3.4·§6")
    for s in SEEDS:
        D = load_D(s, "val")
        sh, ecm = comps[s]
        p = FT.safety_p(sh, D); r = K.risk_of(p); pen = G.ec_pen_table(ecm, D["F"]); P = K.prep(D, p)
        pick, c = K.sequential(D, r, p, P, rule(tau), pen, lam, model, th, GROUPS, "riskcap", return_c=True)
        ev = np.where(D["ev"])[0]
        if len(ev) != 5119:
            raise RuntimeError(f"평가 표본 {len(ev)} ≠ 5119")
        up = metrics(D, D["sel"], ev); st = metrics(D, pick, ev); sf = metrics(D, c, ev)
        # 장면 부트스트랩 (stack − 상류) L2
        sc = D["log"][ev]; u, inv = np.unique(sc, return_inverse=True)
        dl = D["L2w"][ev, pick[ev]] - D["L2w"][ev, D["sel"][ev]]
        sd = np.bincount(inv, dl, len(u)); sn = np.bincount(inv, None, len(u)); rng = np.random.default_rng(0)
        bs = np.array([(w * sd).sum() / (w * sn).sum() for w in (np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u)) for _ in range(10000))])
        out["per_seed"][s] = dict(upstream=dict(L2=up[0], col=up[1]), safety_ec_only=dict(L2=sf[0], col=sf[1]), stack=dict(L2=st[0], col=st[1]),
                                  dL2=st[0] - up[0], dcol=st[1] - up[1], boot_dL2_95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                                  change_rate=float((pick[ev] != D["sel"][ev]).mean()))
        # 사전 등록 교사 대조(판정 규칙에 안 씀): 같은 안전·EC 구성, 판정기만 lang 섞기·끔
        out["per_seed"][s]["teacher_contrast"] = {}
        for nm, gr in CONTRASTS.items():
            if nm in cmodels:
                pk2 = K.sequential(D, r, p, P, rule(tau), pen, lam, cmodels[nm], th, gr, "riskcap")
                m2 = metrics(D, pk2, ev)
                out["per_seed"][s]["teacher_contrast"][nm] = dict(L2=m2[0], col=m2[1], dL2_vs_stack=m2[0] - st[0], dcol_vs_stack=m2[1] - st[1])
        np.savez(os.path.join(W, f"val_pick_s{s}.npz"), tokens=D["tokens"], pick=pick, c=c, sel=D["sel"])
        # 수정(2026-12-02 17:0x, 판정 계산 무관): 온라인 실행부(runtime.py) 동일성 시험용 구성 요소 저장
        cd = os.path.join(W, f"components_s{s}"); os.makedirs(cd, exist_ok=True)
        import pickle, torch
        torch.save(dict(state_dict=sh["model"].state_dict(), temps=sh["temps"].tolist(), dt=int(D["traj"].shape[-1]), n_heads=int(D["fail"].shape[-1])),
                   os.path.join(cd, "safety.pt"))
        pickle.dump(ecm, open(os.path.join(cd, "ec_pen.pkl"), "wb"))
        if model is not None:
            pickle.dump(model, open(os.path.join(cd, "judge.pkl"), "wb"))
        json.dump(dict(tau=tau, delta=DELTA, lam=lam, theta=th, groups=list(GROUPS), K=16, T=6, dt=0.5, frame_dt=0.5,
                       traj_off=NA.TRAJ_OFF.tolist(), traj_scale=NA.TRAJ_SCALE.tolist(), rect=list(NA.RECT)), open(os.path.join(cd, "stack.json"), "w"))
    ps = out["per_seed"].values()
    out["mean"] = dict(upstream_L2=float(np.mean([v["upstream"]["L2"] for v in ps])), stack_L2=float(np.mean([v["stack"]["L2"] for v in ps])),
                       upstream_col=float(np.mean([v["upstream"]["col"] for v in ps])), stack_col=float(np.mean([v["stack"]["col"] for v in ps])),
                       dL2=float(np.mean([v["dL2"] for v in ps])), dcol=float(np.mean([v["dcol"] for v in ps])))
    m = out["mean"]
    out["teacher_contrast_mean"] = {nm: dict(dL2_vs_stack=float(np.mean([v["teacher_contrast"][nm]["dL2_vs_stack"] for v in ps])),
                                             dcol_vs_stack=float(np.mean([v["teacher_contrast"][nm]["dcol_vs_stack"] for v in ps])))
                                    for nm in cmodels}
    out["noninferior"] = bool(m["dL2"] <= 0.005 and m["dcol"] <= 0.0002)
    out["improved"] = bool(all(v["boot_dL2_95"][1] < 0 for v in ps) and m["dcol"] <= 0.0002)
    out["sec"] = time.time() - t0
    json.dump(out, open(jp, "w"), indent=1, default=float)
    print(json.dumps(out, default=float), flush=True)


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "kin":
        cmd_kin(int(sys.argv[2]), sys.argv[3])
    elif c == "select":
        cmd_select()
    elif c == "judge":
        cmd_judge()
    else:
        raise SystemExit(c)
