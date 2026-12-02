# 신규(2026-11-27): NAVSIM EPDMS ≥ 92 — 현재 최종(교체 판정기 적용본)의 남은 손실 진단. 선택·튜닝 없음. CPU 전용.
"""(1) navtest: 이미 계산된 공식 CSV(선택된 궤적 1 개의 token 하위 점수)만 읽어 손실을 하위 점수별로 귀속(읽기 전용, 후보 채점 없음).
(2) navtrain held(9,005 token): 현재 최종 선택을 재현(fit_and_held 와 같은 경로)하고, 직전 실제 선택 고정 token EPDMS 로
    손실 귀속·16 후보 오라클(탐욕)·'더 나은 후보가 필요한 손실'(오라클 후보의 손실)·3 시드 48 후보 오라클을 센다.
사용: $NAVSIM_PY tools/navsim/epdms92/diag92.py --out results/navsim_epdms92_20261127/diag
"""
import argparse
import glob
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common92 as K  # noqa: E402
from common92 import E, SL, TS  # noqa: E402

COLS = ["no_at_fault_collisions", "drivable_area_compliance", "driving_direction_compliance", "traffic_light_compliance", "ego_progress",
        "time_to_collision_within_bound", "lane_keeping", "history_comfort", "two_frame_extended_comfort"]
EV = "evaluation/grpo_navsim_safe_20261116"


def summarize(A, e, extra=None):
    r = dict(n=int(len(e)), epdms=float(e.mean() * 100), loss=float((1 - e).mean() * 100),
             by=dict({c: float(A[:, k].mean() * 100) for k, c in enumerate(K.CATS)}),
             tok_pct=dict({c: float((A[:, k] > 1e-9).mean() * 100) for k, c in enumerate(K.CATS)}))
    if extra:
        r.update(extra)
    return r


def navtest_part():
    rep = {}
    for tag, suf in (("final", "_safetyfilter_ec_switch"), ("prev_final", "_safetyfilter_ec")):
        for s in (0, 1, 2):
            f = glob.glob(os.path.join(EV, f"full_s{s}{suf}", "epdms", "*.csv"))
            assert len(f) == 1
            df = pd.read_csv(f[0]); df = df[df.token != "average_all_frames"]
            sub = df[COLS[:8]].to_numpy(float); ec = df[COLS[8]].to_numpy(float)
            A, e = K.attribute_sub(sub, ec)
            assert np.allclose(e, df["score"].to_numpy(float), atol=1e-9)
            has = np.isfinite(ec)
            ep_ok = (sub[:, :4] >= 1).all(1)
            rep[f"{tag}_s{s}"] = summarize(A, e, dict(prev_frac=float(has.mean()), epdms_prev=float(e[has].mean() * 100), epdms_noprev=float(e[~has].mean() * 100),
                                                     mult_fail_pct=float((~ep_ok).mean() * 100), ep_mean_multpass=float(sub[ep_ok, 4].mean() * 100),
                                                     ec_fail_pct=float((ec[has] < 0.5).mean() * 100)))
    for tag in ("final", "prev_final"):
        keys = [f"{tag}_s{s}" for s in (0, 1, 2)]
        rep[f"{tag}_mean"] = dict(epdms=float(np.mean([rep[k]["epdms"] for k in keys])),
                                  by={c: float(np.mean([rep[k]["by"][c] for k in keys])) for c in K.CATS})
    return rep


def held_part(seeds):
    ec_model, lam = K.ec_model_lam()
    rep, D = {}, {}
    for s in seeds:
        sw = pickle.load(open(os.path.join(K.FINAL, f"switch_s{s}.pkl"), "rb"))
        rule = TS.rule_of(s)
        d, EC, risk, p, pen = K.load_held(s, ec_model)
        base, new, cc, _, _ = K.final_pick(d, risk, p, pen, rule, lam, sw)
        o, e, ec = E.evaluate(d, new, EC)
        S = SL.token_S(d, EC, new)            # (n,16) 직전 실제 선택 고정
        n = len(new); ar = np.arange(n)
        assert np.allclose(S[ar, new], e)
        A, e2 = K.attribute_sub(d["sub"][ar, new], ec)
        assert np.allclose(e2, e)
        best = S.max(1); bi = S.argmax(1)
        Snv = np.where(d["veto"], -np.inf, S); bnv = Snv.max(1); bnv = np.where(np.isfinite(bnv), bnv, e)
        gain = best - e
        frac = A / np.maximum(A.sum(1, keepdims=True), 1e-12)
        # 오라클 후보의 손실(= 16 후보로는 못 고치는 손실)
        ecb = np.array([EC[i, bi[i], new[d['prev'][i]]] if d["prev"][i] >= 0 else np.nan for i in range(n)])
        Ab, eb = K.attribute_sub(d["sub"][ar, bi], ecb)
        assert np.allclose(eb, best)
        mult_ok = (d["sub"][..., :4] >= 1).all(-1)
        fm = ~mult_ok[ar, new]
        rep[f"s{s}"] = summarize(A, e, dict(
            base_epdms=float(E.evaluate(d, base, EC)[1].mean() * 100),
            oracle16=float(best.mean() * 100), oracle16_nonveto=float(bnv.mean() * 100),
            fixable_by=dict({c: float((frac[:, k] * gain).mean() * 100) for k, c in enumerate(K.CATS)}),
            unfixable_by=dict({c: float(Ab[:, k].mean() * 100) for k, c in enumerate(K.CATS)}),
            mult_fail_pct=float(fm.mean() * 100), mult_fail_none_pass_pct=float((mult_ok.sum(1)[fm] == 0).mean() * 100) if fm.any() else None,
            gain_mass={f"({lo},{hi}]": float(((gain > lo) & (gain <= hi)) @ gain / n * 100) for lo, hi in [(0, 0.02), (0.02, 0.05), (0.05, 0.1), (0.1, 0.3), (0.3, 1.01)]},
            oracle_prev=float(best[d["prev"] >= 0].mean() * 100), cur_prev=float(e[d["prev"] >= 0].mean() * 100),
            switch_vs_c=float((new != cc).mean() * 100)))
        D[s] = dict(d=d, new=new, e=e, S=S)
        print(f"[held s{s}] EPDMS {o['epdms']:.3f} 오라클16 {best.mean()*100:.3f} ({time.strftime('%T')})", flush=True)
    # 3 시드 48 후보 오라클: 시드 s 의 직전 실제 선택 궤적을 고정하고 세 모델 후보 48 개 중 최대
    if len(seeds) == 3:
        toks = D[seeds[0]]["d"]["tokens"]
        for s in seeds:
            assert np.array_equal(D[s]["d"]["tokens"], toks)
        e14, e1, e0 = {}, {}, {}
        for s in seeds:
            e14[s], e1[s], e0[s] = E.all_epdms(D[s]["d"])
        for s in seeds:
            d, new = D[s]["d"], D[s]["new"]
            n = len(new); best = D[s]["S"].max(1).copy()
            for t in seeds:
                if t == s:
                    continue
                dt_ = D[t]["d"]
                for i in range(n):
                    pv = d["prev"][i]
                    if pv < 0:
                        v = e14[t][i]
                    else:
                        ok, _ = E.pair_ec_matrix(dt_["states"][i], d["states"][pv][new[pv]][None], d["start"][i] - d["start"][pv])
                        v = np.where(ok[:, 0] > 0.5, e1[t][i], e0[t][i])
                    best[i] = max(best[i], v.max())
            rep[f"s{s}"]["oracle48"] = float(best.mean() * 100)
            print(f"[held s{s}] 오라클48 {best.mean()*100:.3f} ({time.strftime('%T')})", flush=True)
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rep = dict(navtest=navtest_part())
    json.dump(rep, open(os.path.join(a.out, "diag.json"), "w"), indent=1, ensure_ascii=False)
    rep["held"] = held_part(a.seeds)
    json.dump(rep, open(os.path.join(a.out, "diag.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps(rep, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
