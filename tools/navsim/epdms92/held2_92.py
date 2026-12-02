# 신규(2026-11-30): NAVSIM EPDMS ≥ 92 §7.3 — tune 에서 고른 설정 하나를 tune ext 전체로 학습하고 held 를 1 회 평가(현재 최종 대비).
"""--model/--variant/--theta 는 §7.2 규칙으로 tune 에서 고른 값만(tune2_92.py grid.json + decide 결과). held 는 이 스크립트에서 설정 하나로만 읽는다.
비교 대상 = 현재 최종(cur 모델, epdms90 final/switch_s{s}.pkl θ 0.01 — 11-24 확정 파이프라인 그대로).
--held 없이 돌리면 학습(models.pkl)만 한다. 산출 --out/held_eval.json.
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
import common92 as K  # noqa: E402
import fastsw as FS  # noqa: E402
import stage2_lib as S2  # noqa: E402
import tune2_92 as T  # noqa: E402
from common92 import E, SL  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["cur", "new"])
    ap.add_argument("--variant", required=True)
    ap.add_argument("--theta", required=True, help="실수 또는 inf(heads_map 판정기 없음)")
    ap.add_argument("--bag", type=int, default=5)
    ap.add_argument("--out", required=True)
    ap.add_argument("--held", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    cfg = T.VARIANTS[a.variant]; gs = cfg["groups"]
    th = np.inf if a.theta == "inf" else float(a.theta)
    kw = dict(max_iter=T.H["max_iter"], lr=T.H["lr"], leaves=T.H["leaves"])
    ec_model, lam = K.ec_model_lam()
    seeds = [0, 1, 2]
    path = os.path.join(a.out, "models.pkl")
    if os.path.exists(path):
        models = pickle.load(open(path, "rb"))
    else:
        models, rows = {}, {}
        for s in seeds:
            d, EC, risk, p, pen, rule = S2.load(a.model, s, "tune", ec_model)
            tr = np.arange(len(d["prev"]))
            hs = None
            if cfg["heads"]:
                P0 = FS.prep(d, p, None)
                p, hs = S2.mheads_table(d, p, P0, tr, np.array([], int), d["log"])   # 판정기 학습 행 = 안쪽 2 겹 값, 배포 헤드 = tune 전체 학습
                assert np.isfinite(p).all()
                risk = 1 - np.prod(1 - p, -1)
            base = S2.sequential2(d, risk, p, None, rule, pen, lam)
            pca = SL.fit_pca(d["feat"]) if "feat" in gs else None
            P = FS.prep(d, p, pca)
            X, y, g = S2.train_rows2(d, p, P, base, pen, EC, tr, gs)
            rows[s] = (X, y, d["log"][g], pca, hs)
            print(f"[{a.model} s{s}] 학습 행 {len(y)} ({time.time() - t0:.0f}s)", flush=True)
            del d, EC
        if np.isfinite(th):
            if cfg["pool"]:
                m = SL.fit_bag(np.concatenate([rows[s][0] for s in seeds]), np.concatenate([rows[s][1] for s in seeds]),
                               np.concatenate([rows[s][2] for s in seeds]), B=a.bag, **kw)
                for s in seeds:
                    models[s] = dict(model=m)
            else:
                for s in seeds:
                    models[s] = dict(model=SL.fit_bag(rows[s][0], rows[s][1], rows[s][2], B=a.bag, **kw))
        for s in seeds:
            models.setdefault(s, dict(model=None))
            models[s].update(pca=rows[s][3], mheads=rows[s][4], model_kind=a.model, variant=a.variant, theta=a.theta, groups=list(gs),
                             trained_on="navtrain tune ext 전체" + (" (3 시드 행 묶음)" if cfg["pool"] else ""))
        pickle.dump(models, open(path, "wb"))
        print(f"학습 끝 ({time.time() - t0:.0f}s)", flush=True)
    if not a.held:
        return
    rep = dict(model=a.model, variant=a.variant, theta=a.theta, seeds={}, time=time.strftime("%F %T"))
    EB, EN, toks = [], [], None
    for s in seeds:
        # 현재 최종(cur held, 11-24 판정기)
        sw = pickle.load(open(os.path.join(K.FINAL, f"switch_s{s}.pkl"), "rb"))
        dc, ECc, riskc, pc, penc = K.load_held(s, ec_model)
        _, cur, _, _, _ = K.final_pick(dc, riskc, pc, penc, S2.TS.rule_of(s), lam, sw)
        co, ce, _ = E.evaluate(dc, cur, ECc)
        # 새 설정
        d, EC, risk, p, pen, rule = S2.load(a.model, s, "held", ec_model)
        assert np.array_equal(d["tokens"], dc["tokens"]) and np.array_equal(d["prev"], dc["prev"])
        mm = models[s]
        if cfg["heads"]:
            p = S2.pred_mheads(mm["mheads"], d, p, FS.prep(d, p, None), np.arange(len(d["prev"])))
            risk = 1 - np.prod(1 - p, -1)
        P = FS.prep(d, p, mm["pca"])
        new = S2.sequential2(d, risk, p, P if mm["model"] is not None else None, rule, pen, lam, mm["model"], th, gs, "riskcap")
        no, ne, _ = E.evaluate(d, new, EC)
        hp = d["prev"] >= 0
        rep["seeds"][f"s{s}"] = dict(cur=co, new=no, delta={k: no[k] - co[k] for k in co if isinstance(co[k], float)}, boot=E.cluster_boot(ce, ne, d["log"]),
                                     delta_with_prev=float((ne - ce)[hp].mean() * 100), delta_no_prev=float((ne - ce)[~hp].mean() * 100))
        if toks is not None:
            assert np.array_equal(toks, d["tokens"])
        toks = d["tokens"]; EB.append(ce); EN.append(ne); lg = d["log"]; hp0 = hp
        print(f"[held s{s}] 현재 {co['epdms']:.3f} → {no['epdms']:.3f} Δ {no['epdms'] - co['epdms']:+.3f} {rep['seeds'][f's{s}']['boot']['ci']} ({time.time() - t0:.0f}s)", flush=True)
        del d, EC, dc, ECc
    b, n = np.mean(EB, 0), np.mean(EN, 0)
    rep["seed_mean"] = dict(cur=float(b.mean() * 100), new=float(n.mean() * 100), boot=E.cluster_boot(b, n, lg),
                            delta_with_prev=float((n - b)[hp0].mean() * 100), delta_no_prev=float((n - b)[~hp0].mean() * 100))
    sm = rep["seed_mean"]
    sm["pass_rule3"] = bool(sm["boot"]["mean"] > 0 and sm["boot"]["ci"][0] > 0)
    sm["navtest_projection"] = 90.60 + 0.9 * sm["boot"]["mean"]
    sm["pass_rule4_projection"] = bool(sm["navtest_projection"] >= 92.0)
    json.dump(rep, open(os.path.join(a.out, "held_eval.json"), "w"), indent=1, ensure_ascii=False)
    print("[3 시드 평균 held]", json.dumps(sm, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
