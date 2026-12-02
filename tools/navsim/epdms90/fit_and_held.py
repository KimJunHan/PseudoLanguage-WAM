# 신규(2026-11-23): navtest EPDMS ≥ 90 작업 — 고른 설정으로 시드별 최종 교체 판정기를 tune 전체로 학습하고, held 분할을 1회 평가한다.
# 기존 소스 무수정. CPU 전용.
"""--chosen(tune_switch.py 교차 적합에서 고른 설정: groups·restrict·theta·bag)로 시드마다:
  (1) tune 분할 전체(로그 해시 tune 쪽, 헤드 학습 창 [5000,35000) 제외)로 판정기 학습 → switch_s{seed}.pkl (model, pca, groups, 설정)
  (2) --held 가 주어지면 held 분할(기존 9,005 token, 로그가 tune 과 겹치지 않음)을 1회만 평가:
      기준(현재 최종 = 규칙 A + EC 선택) vs 새 선택, 하위 점수, 교체율, 로그 단위 짝지은 부트스트랩 10,000 회,
      직전 있음/없음 token 별 이득(navtest 직전 비율 환산용), 3 시드 평균.
held 는 이 스크립트에서만, 설정 하나로만 읽는다.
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
import switch_lib as SL  # noqa: E402
import tune_switch as TS  # noqa: E402
from switch_lib import E  # noqa: E402

GSETS = dict(all=SL.GROUPS, nofeat=tuple(g for g in SL.GROUPS if g != "feat"), noecpen=tuple(g for g in SL.GROUPS if g != "ecpen"))


def held_dirs(seed):
    if seed == 0:
        return [os.path.join(TS.ECROOT, "held_s0")]
    return [os.path.join(TS.W, "dump", f"s{seed}_held")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chosen", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", required=True)
    ap.add_argument("--held", action="store_true", help="held 1회 평가(설정 확정 뒤에만)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    ch = json.load(open(a.chosen))
    gs = tuple(ch["groups"]) if isinstance(ch["groups"], list) else GSETS[ch["groups"]]
    rs, th, bag = ch["restrict"], float(ch["theta"]), int(ch["bag"])
    kw = dict(max_iter=int(ch.get("max_iter", 400)), lr=float(ch.get("lr", 0.05)), leaves=int(ch.get("leaves", 31)))
    ecsel = json.load(open(os.path.join(TS.ECROOT, "select_s0", "chosen.json")))
    ec_model = pickle.load(open(os.path.join(TS.ECROOT, "select_s0", "learned_head.pkl"), "rb"))["model"]   # 이 프로젝트가 만든 파일(신뢰 출처)
    lam = ecsel["lam"]
    rep = dict(chosen=ch, seeds={}, time_start=time.strftime("%F %T"))
    E_base, E_new, logs_all, prev_all, toks_all = [], [], [], [], []
    for seed in a.seeds:
        rule = TS.rule_of(seed)
        path = os.path.join(a.out, f"switch_s{seed}.pkl")
        if not os.path.exists(path):
            d, EC, risk, p, pen = TS.load_seed(seed, "ext", ec_model)
            base = SL.run_sequential(d, risk, p, rule, pen, lam)
            pca = SL.fit_pca(d["feat"])
            X, y, ri = SL.train_matrix(d, p, base, pen, EC, pca, gs, return_rows=True)
            mdl = SL.fit_bag(X, y, d["log"][ri], B=bag, **kw) if bag > 1 else SL.fit_switch(X, y, **kw)
            with open(path + ".tmp", "wb") as f:
                pickle.dump(dict(model=mdl, pca=pca, groups=list(gs), groups_name=str(ch["groups"]), hgb=kw, restrict=rs, theta=th, bag=bag, seed=seed,
                                 n_train_rows=int(len(y)), n_train_tokens=int(len(base)), n_train_logs=int(len(np.unique(d["log"]))),
                                 heads=TS.HEADS[seed], trained_on="navtrain tune(ext) 분할 전체"), f)
            os.replace(path + ".tmp", path)
            print(f"[s{seed}] 학습 {len(base)} token {len(y)} 행 → {path} ({time.time() - t0:.0f}s)", flush=True)
            del d, EC, X, y
        if not a.held:
            continue
        sw = pickle.load(open(path, "rb"))
        d = SL.load_multi(held_dirs(seed), os.path.join(TS.W, "chains_ext.npz"), "held", os.path.join(TS.W, "ego_infos_ext.npz"))
        EC = SL.ec_tables(d, os.path.join(TS.W, "tables", f"ec_held_s{seed}.npz"))
        risk, p = E.safety_risk(d, os.path.join(TS.HEADS[seed], "heads_x", "heads.pt"))
        pen = SL.ec_pen_table(ec_model, SL.kin_all(d))
        Cij, Gij = SL.precompute(d, risk, p, rule, pen, lam, sw["model"], sw["pca"], tuple(sw["groups"]))
        base = SL.fast_sequential(d, risk, rule, Cij, None, 0.0)
        assert np.array_equal(base, SL.run_sequential(d, risk, p, rule, pen, lam)), "기준 선택 불일치"
        new = SL.fast_sequential(d, risk, rule, Cij, Gij, th, None if rs == "none" else rs)
        bo, be, _ = E.evaluate(d, base, EC)
        no, ne, _ = E.evaluate(d, new, EC)
        hp = d["prev"] >= 0
        r = dict(n=int(len(base)), logs=int(len(np.unique(d["log"]))), prev_frac=float(hp.mean()), base=bo, new=no,
                 delta={k: no[k] - bo[k] for k in ("epdms", "nc", "dac", "ddc", "tlc", "ep", "ttc", "lk", "hc", "ec")},
                 boot=E.cluster_boot(be, ne, d["log"]), switch=float((new != base).mean()),
                 delta_with_prev=float((ne - be)[hp].mean() * 100), delta_no_prev=float((ne - be)[~hp].mean() * 100),
                 helped=float((ne > be + 1e-9).mean()), hurt=float((ne < be - 1e-9).mean()))
        r["navtest_projection_prev83"] = 0.83 * r["delta_with_prev"] + 0.17 * r["delta_no_prev"]
        rep["seeds"][f"s{seed}"] = r
        if toks_all:
            assert np.array_equal(toks_all[0], d["tokens"]), "시드 사이 held token 순서가 다르다"
        toks_all.append(d["tokens"])
        E_base.append(be); E_new.append(ne); logs_all.append(np.char.add(f"s{seed}|", d["log"])); prev_all.append(hp)
        print(f"[s{seed} held] {bo['epdms']:.3f} → {no['epdms']:.3f} Δ {r['delta']['epdms']:+.3f} CI {r['boot']['ci']} 교체 {r['switch']:.3f} "
              f"직전 있음 {r['delta_with_prev']:+.3f} 없음 {r['delta_no_prev']:+.3f} → navtest 환산 {r['navtest_projection_prev83']:+.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)
    if a.held and len(a.seeds) > 1:
        # 시드마다 held token 집합이 같다 → 3 시드 평균 token 점수의 로그 단위 부트스트랩
        nb = np.mean(E_base, 0); nn = np.mean(E_new, 0)
        lg = logs_all[0].copy(); lg = np.array([x.split("|", 1)[1] for x in lg])
        rep["seed_mean"] = dict(base=float(nb.mean() * 100), new=float(nn.mean() * 100), boot=E.cluster_boot(nb, nn, lg),
                                delta_with_prev=float((nn - nb)[prev_all[0]].mean() * 100), delta_no_prev=float((nn - nb)[~prev_all[0]].mean() * 100))
        rep["seed_mean"]["navtest_projection_prev83"] = 0.83 * rep["seed_mean"]["delta_with_prev"] + 0.17 * rep["seed_mean"]["delta_no_prev"]
        print("[3 시드 평균 held]", json.dumps(rep["seed_mean"], ensure_ascii=False), flush=True)
    rep["time_end"] = time.strftime("%F %T")
    if a.held:
        json.dump(rep, open(os.path.join(a.out, "held_eval.json"), "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
