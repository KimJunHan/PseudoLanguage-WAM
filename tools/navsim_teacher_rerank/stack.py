# 신규(2026-12-02): NAVSIM 교사 재선택 머리 — '스택 안' 방식(주 판정) 판정기 재학습과 held2 1 회 판정(docs/navsim_teacher_rerank_20261202.md §5·§6).
"""머리 삽입 위치 = 스택 첫 단계 점수. 스택(안전 필터 규칙 A → EC 벌점 선택 → 교체 판정기 pcm_ag_lang θ0)은 코드·설정·학습 절차 그대로이고,
모델 계획 점수 raw16 자리에 머리 점수를 넣는다:
  h_m = −(ŷ_m + μ·p̂_m)  (머리 선택 규칙과 같은 순위),  a = tune 에서 [token 별 raw16 표준편차 평균] / [token 별 h 표준편차 평균](시드·군마다, OOF h),
  resc'_m = a·h_m + (resc_m − raw_m)   (배포 box 재채점의 −999 충돌 표시를 그대로 유지), sel' = argmax resc'.
그 밖의 입력(raw16·veto·위험·EC 벌점·지도·에이전트·교사 답 특징)은 그대로. 판정기는 held_ag.py 와 같은 절차로 tune 3 시드 묶음 재학습
(tune 행의 h 는 머리 선택 단계의 2 겹 OOF 값 — 표본 안 예측 없음).
명령
  fit <arm>  : tune 3 시드 → stack_models_{arm}.pkl
  judge      : held2 1 회(judge.json 있으면 거부) — 현재 최종 스택, 스택+머리 G/S/O, 머리 단독 G/S/O, 모델 원출력.
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
for p in ("navsim/epdms91", "navsim/epdms92", "navsim/epdms92_lang", "navsim/epdms90", "navsim/ec_consistency"):
    sys.path.insert(0, os.path.join(ROOT, "tools", p))
import common92 as K  # noqa: E402
import fastsw as FS  # noqa: E402
import tune_ag as T  # noqa: E402
import lang_lib as LL  # noqa: E402
import langfeat as LF  # noqa: E402
import held_ag as HA  # noqa: E402
import mapfeat92 as MF  # noqa: E402
import agfeat as AG  # noqa: E402
from common92 import E, SL, TS  # noqa: E402

W = os.path.join(ROOT, "results/navsim_teacher_rerank_20261202")
VARIANT = "pcm_ag_lang"; THETA = 0.0
CUR_MODELS = os.path.join(ROOT, "results/navsim_epdms91_20261130/held/models.pkl")
SEEDS = (0, 1, 2)


def load_tune(s, ec_model):
    return HA.load_full("cur", s, "tune", ec_model)


def load_held2(s, ec_model):
    dd = os.path.join(W, "held2", f"s{s}")
    d = SL.load_multi([dd], os.path.join(W, "chains_held2.npz"), "held2", os.path.join(W, "ego_held2.npz"))
    os.makedirs(os.path.join(W, "tables"), exist_ok=True)
    EC = SL.ec_tables(d, os.path.join(W, "tables", f"ec_held2_s{s}.npz"))
    risk, p = E.safety_risk(d, os.path.join(TS.HEADS[s], "heads_x", "heads.pt"))
    pf = os.path.join(W, "tables", f"pen_held2_s{s}.npz")
    if os.path.exists(pf) and np.array_equal(np.load(pf)["tokens"], d["tokens"]):
        pen = np.load(pf)["pen"]
    else:
        pen = SL.ec_pen_table(ec_model, SL.kin_all(d)); np.savez(pf, tokens=d["tokens"], pen=pen)
    rule = TS.rule_of(s)
    m = np.load(os.path.join(dd, "modes.npz"))
    tok = m["tokens"].astype(str); ix = {t: i for i, t in enumerate(tok)}; j = np.array([ix[t] for t in d["tokens"]])
    tr = ((m["modes16"].astype(np.float32) - SL.C.NORM_OFFSET) / SL.C.NORM_SCALE).reshape(len(tok), 16, 16)[j]
    if not (np.array_equal(tr, d["traj"]) and np.array_equal(m["resc16"][j].astype(np.float64), d["resc"])):
        raise RuntimeError("held2 덤프 궤적/rescore 가 판정 자료와 다르다")
    MF.run_dir(dd)
    mz = np.load(os.path.join(dd, "mapfeat.npz")); assert np.array_equal(mz["tokens"], m["tokens"])
    d["mf"] = mz["mf"][j].astype(np.float64)
    af = np.load(os.path.join(dd, "agfeat.npz"))["af"] if os.path.exists(os.path.join(dd, "agfeat.npz")) else AG.compute_dir(dd)
    d["af"] = af[j].astype(np.float64)
    A = dict(np.load(os.path.join(W, "teacher_ans_held2.npz")))
    d["lf"] = LF.lang_features(d, LF.own_index(d, A), A)
    for k in ("mf", "af", "lf"):
        if not np.isfinite(d[k]).all():
            raise RuntimeError(f"비유한 특징 {k}")
    return d, EC, risk, p, pen, rule


def head_score(l2hat, pcol, mu):
    return -(l2hat + mu * pcol)


def insert(d, h, a):
    """머리 점수를 스택 첫 단계 점수 자리에 넣은 사본."""
    d2 = dict(d)
    d2["resc"] = a * h + (d["resc"] - d["raw"])
    d2["sel"] = np.argmax(d2["resc"], 1)
    return d2


def align(tokens_src, arr, tokens_dst):
    ix = {t: i for i, t in enumerate(np.asarray(tokens_src).astype(str))}
    return arr[np.array([ix[t] for t in np.asarray(tokens_dst).astype(str)])]


def cmd_fit(arm):
    out_p = os.path.join(W, f"stack_models_{arm}.pkl")
    if os.path.exists(out_p):
        raise SystemExit(f"{out_p} 있음")
    cfg = T.VARIANTS[VARIANT]; gs = cfg["groups"]
    assert cfg["pool"] and not cfg["heads"]
    kw = dict(max_iter=T.H["max_iter"], lr=T.H["lr"], leaves=T.H["leaves"])
    ec_model, lam = K.ec_model_lam()
    rows, scale = {}, {}
    t0 = time.time()
    for s in SEEDS:
        d, EC, risk, p, pen, rule = load_tune(s, ec_model)
        di = insert(d, d["raw"], 1.0)   # 항등 단언: 머리 점수 = 모델 raw 면 스택 입력이 원래와 비트 동일
        if not (np.array_equal(di["resc"], d["resc"]) and np.array_equal(di["sel"], d["sel"])):
            raise RuntimeError("삽입 항등 실패 — 삽입 식이 배포 첫 단계를 재현하지 않는다")
        o = np.load(os.path.join(W, f"oof_s{s}_{arm}.npz"))
        h = align(o["tokens"], head_score(o["l2hat"], o["pcol"], float(o["mu"])), d["tokens"])
        a = float(d["raw"].std(1).mean() / max(h.std(1).mean(), 1e-12))
        scale[s] = a
        d2 = insert(d, h, a)
        base = LL.sequential3(d2, risk, p, None, rule, pen, lam)
        P = FS.prep(d2, p, None)
        X, y, g = LL.train_rows3(d2, p, P, base, pen, EC, np.arange(len(d2["prev"])), gs)
        rows[s] = (X, y, d2["log"][g])
        print(f"[fit {arm} s{s}] a {a:.4f}, 첫 단계 선택이 모델 원출력과 다른 비율 {(d2['sel'] != d['sel']).mean():.3f}, 학습 행 {len(y)} ({time.time() - t0:.0f}s)", flush=True)
        del d, d2, EC
    m = SL.fit_bag(np.concatenate([rows[s][0] for s in SEEDS]), np.concatenate([rows[s][1] for s in SEEDS]),
                   np.concatenate([rows[s][2] for s in SEEDS]), B=5, **kw)
    pickle.dump(dict(model=m, scale=scale, variant=VARIANT, theta=THETA, groups=list(gs), arm=arm,
                     trained_on="navtrain tune ext 전체(3 시드 행 묶음), 머리 h = 2 겹 OOF"), open(out_p, "wb"))
    print(f"[fit {arm}] 저장 {out_p} ({time.time() - t0:.0f}s)", flush=True)


def boot_lower(diff, logs, q, n=10000, seed=0):
    """로그 단위 부트스트랩 하한(백분위 q) — diff (token,) = 3 시드 평균 점수 차(점)."""
    r = np.random.default_rng(seed)
    g = np.unique(logs, return_inverse=True)[1]; G = g.max() + 1
    sd = np.bincount(g, diff, G); sn = np.bincount(g, None, G)
    m = np.empty(n)
    for k in range(n):
        w = np.bincount(r.integers(0, G, G), minlength=G)
        m[k] = (w * sd).sum() / (w * sn).sum()
    return float(np.percentile(m, q))


def cmd_judge():
    jp = os.path.join(W, "judge.json")
    if os.path.exists(jp):
        raise SystemExit("judge.json 이 이미 있다 — held2 판정은 1 회")
    need = [f"final_s{s}_{a}.npz" for s in SEEDS for a in "GSO"] + [f"stack_models_{a}.pkl" for a in "GSO"]
    miss = [f for f in need if not os.path.exists(os.path.join(W, f))]
    if miss:
        raise SystemExit(f"없음 {miss}")
    gs = tuple(T.VARIANTS[VARIANT]["groups"])
    ec_model, lam = K.ec_model_lam()
    cur = pickle.load(open(CUR_MODELS, "rb"))
    SM = {a: pickle.load(open(os.path.join(W, f"stack_models_{a}.pkl"), "rb")) for a in "GSO"}
    R = dict(seeds={}); per = {}; logs = toks = None
    for s in SEEDS:
        d, EC, risk, p, pen, rule = load_held2(s, ec_model)
        assert cur[s]["variant"] == VARIANT and str(cur[s]["theta"]) in ("0", "0.0") and cur[s]["pca"] is None
        r = {}
        P = FS.prep(d, p, None)
        picks = dict(raw=d["sel"].copy(),
                     cur=LL.sequential3(d, risk, p, P, rule, pen, lam, cur[s]["model"], THETA, gs, "riskcap"))
        for a in "GSO":
            f = np.load(os.path.join(W, f"final_s{s}_{a}.npz"))
            lh = align(f["held2_tokens"], f["held2_l2hat"], d["tokens"]); pc = align(f["held2_tokens"], f["held2_pcol"], d["tokens"])
            mu = float(f["mu"])
            picks[f"head_{a}"] = (lh + mu * pc).argmin(1)
            d2 = insert(d, head_score(lh, pc, mu), SM[a]["scale"][s])
            P2 = FS.prep(d2, p, None)
            picks[f"stack_{a}"] = LL.sequential3(d2, risk, p, P2, rule, pen, lam, SM[a]["model"], THETA, gs, "riskcap")
            r[f"gate_{a}"] = float(f["gate"]); r[f"mu_{a}"] = mu
        for k, pk in picks.items():
            o, e, _ = E.evaluate(d, pk, EC)
            r[k] = o; per.setdefault(k, []).append(e * 100)
            r[f"changed_vs_cur_{k}"] = float((pk != picks["cur"]).mean())
        R["seeds"][f"s{s}"] = r
        if toks is not None:
            assert np.array_equal(toks, d["tokens"])
        toks = d["tokens"]; logs = d["log"]
        print(f"[s{s}] " + " ".join(f"{k} {r[k]['epdms']:.3f}" for k in picks), flush=True)
        del d, EC
    g = lambda k: np.array([R["seeds"][f"s{s}"][k]["epdms"] for s in SEEDS])
    mean = lambda k: np.mean(per[k], 0)
    out = {}
    for mode in ("stack", "head"):
        G_, S_, O_ = f"{mode}_G", f"{mode}_S", f"{mode}_O"
        dC = g(G_) - g("cur"); dS = g(G_) - g(S_); dO = g(G_) - g(O_)
        dfc = mean(G_) - mean("cur"); dfs = mean(G_) - mean(S_); dfo = mean(G_) - mean(O_)
        bc = E.cluster_boot(mean("cur") / 100, mean(G_) / 100, logs)
        lowS = boot_lower(dfs, logs, 0.8333); lowO = boot_lower(dfo, logs, 0.8333)
        c1 = bool(dC.mean() >= -0.10 and bc["ci"][0] >= -0.30)
        c2 = bool(dS.mean() > 0 and (dS > 0).all() and dO.mean() > 0 and (dO > 0).all() and lowS > 0 and lowO > 0)
        out[mode] = dict(EPDMS=dict(G=g(G_).tolist(), S=g(S_).tolist(), O=g(O_).tolist(), cur=g("cur").tolist(), raw=g("raw").tolist()),
                         d_G_cur=dC.tolist(), d_G_S=dS.tolist(), d_G_O=dO.tolist(), boot_G_cur=bc, low0_83_G_S=lowS, low0_83_G_O=lowO,
                         c1_noninferior=c1, c2_attrib=c2, improves=bool(bc["ci"][0] > 0))
        print(f"[{mode}] G {g(G_).mean():.3f} S {g(S_).mean():.3f} O {g(O_).mean():.3f} cur {g('cur').mean():.3f} | ΔG−cur {dC.round(3)} {bc['ci']} "
              f"| ΔG−S {dS.round(3)} 하한 {lowS:.3f} | ΔG−O {dO.round(3)} 하한 {lowO:.3f} → 비열등 {c1} 귀속 {c2}", flush=True)
    R.update(out, primary="stack", time=time.strftime("%F %T"),
             rule="문서 §6: C1 비열등 = 3 시드 평균 Δ(G−현재 최종) ≥ −0.10 점 & 로그 부트스트랩 95 % 하한 ≥ −0.30; "
                  "C2 귀속 = Δ(G−S),(G−O) 평균 > 0·세 시드 > 0·로그 부트스트랩 0.83 백분위 > 0; 개선 = 95 % 하한 > 0. 주 판정 = stack")
    json.dump(R, open(jp, "w"), indent=1, ensure_ascii=False)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("arm", nargs="?")
    a = ap.parse_args()
    if a.cmd == "fit":
        if a.arm not in ("G", "S", "O"):
            raise SystemExit("arm 은 G/S/O")
        cmd_fit(a.arm)
    elif a.cmd == "judge":
        cmd_judge()


if __name__ == "__main__":
    main()
