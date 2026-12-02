# 신규(2026-11-23): NAVSIM navtest EPDMS ≥ 90 작업 — 남은 손실 진단(navtrain tune 분할만). 기존 소스 무수정. CPU 전용.
"""현재 최종 선택(규칙 A + 직전 프레임 EC 벌점 선택)이 navtrain tune 분할에서 잃는 EPDMS 를 하위 점수·token 유형별로 나누고,
16 후보 안에 더 나은 후보가 있는지(후보 선택 문제) 아니면 16 개 모두 실패인지(후보 집합 한계) 센다.
손실 귀속(token 마다 1 − EPDMS 를 나눔):
  곱 항(NC·DAC·DDC·TLC) 중 하나라도 < 1 이면 그 token 손실 전부를 곱 항 실패에 돌린다(여럿이면 NC > DAC > DDC > TLC 순 첫 실패).
  아니면 가중 항 손실 w_k (1 − s_k) / W (W = 16, 직전 없음은 14) 를 EP·TTC·LK·HC·EC 에 나눈다.
'고칠 수 있음' = 같은 token 의 16 후보(직전 선택 고정, EC 포함) 중 token EPDMS 가 현재보다 0.05 이상 높은 후보가 있음.
사용: $NAVSIM_PY tools/navsim/epdms90/diagnose.py --out results/navsim_epdms90_20261123/diag_tune.json
"""
import argparse
import json
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "ec_consistency"))
import ec_lib as E  # noqa: E402
import ec_select as ES  # noqa: E402

ROOT = "results/navsim_ec_consistency_20261123"


def load(split, name):
    d = E.load_split(os.path.join(ROOT, name), os.path.join(ROOT, "chains.npz"), split, ego_npz=os.path.join(ROOT, "ego_infos_chains.npz"))
    z = np.load(os.path.join(ROOT, "select_s0", f"tables_{name}.npz"))
    assert np.array_equal(z["tokens"], d["tokens"])
    m = np.load(os.path.join(ROOT, name, "modes.npz"))
    pos = {t: i for i, t in enumerate(m["tokens"].astype(str))}
    d["cmd"] = m["cmd"][[pos[t] for t in d["tokens"]]]
    return d, z["EC"]


def current_pick(d, EC, heads, rule, learned):
    risk, p = E.safety_risk(d, heads)
    base = E.sequential_select(d, risk, rule, None, 0.0)
    F = ES.kin_all(d)
    rows = np.where(d["prev"] >= 0)[0]
    tab = ES.predict_all(learned, F, rows)
    pick = E.sequential_select(d, risk, rule, lambda i, j: tab[i, j], 10.0, "A_then_pen")
    return base, pick, risk


def token_scores(d, EC, pick):
    """현재 선택 기준 token 별 (16,) EPDMS — 직전 선택 고정."""
    n = len(pick)
    e14, e1, e0 = E.all_epdms(d)
    S = np.empty((n, 16))
    ec_cur = np.full(n, np.nan)
    for i in range(n):
        p = d["prev"][i]
        if p < 0:
            S[i] = e14[i]
        else:
            ec = EC[i, :, pick[p]]
            S[i] = np.where(ec > 0.5, e1[i], e0[i])
            ec_cur[i] = ec[pick[i]]
    return S, ec_cur


def attribute(d, pick, ec_cur):
    n = len(pick)
    ar = np.arange(n)
    s = d["sub"][ar, pick]
    cats = ["nc", "dac", "ddc", "tlc", "ep", "ttc", "lk", "hc", "ec"]
    A = np.zeros((n, len(cats)))
    for i in range(n):
        mult = s[i, :4]
        has_ec = np.isfinite(ec_cur[i])
        W = 16.0 if has_ec else 14.0
        tot = 5 * s[i, 4] + 5 * s[i, 5] + 2 * s[i, 6] + 2 * s[i, 7] + (2 * ec_cur[i] if has_ec else 0)
        e = np.prod(mult) * tot / W
        if (mult < 1).any():
            A[i, int(np.argmax(mult < 1))] = 1 - e
        else:
            A[i, 4] = 5 * (1 - s[i, 4]) / W; A[i, 5] = 5 * (1 - s[i, 5]) / W
            A[i, 6] = 2 * (1 - s[i, 6]) / W; A[i, 7] = 2 * (1 - s[i, 7]) / W
            if has_ec:
                A[i, 8] = 2 * (1 - ec_cur[i]) / W
    return cats, A


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="tune")
    ap.add_argument("--name", default="tune_s0")
    ap.add_argument("--heads-dir", default="results/navsim_safety_scorer_safe_20261117")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rule = json.load(open(os.path.join(a.heads_dir, "rule_chosen.json")))
    learned = pickle.load(open(os.path.join(ROOT, "select_s0", "learned_head.pkl"), "rb"))["model"]
    d, EC = load(a.split, a.name)
    base, pick, risk = current_pick(d, EC, os.path.join(a.heads_dir, "heads_x", "heads.pt"), rule, learned)
    S, ec_cur = token_scores(d, EC, pick)
    n = len(pick); ar = np.arange(n)
    cur = S[ar, pick]
    cats, A = attribute(d, pick, ec_cur)
    assert np.allclose(A.sum(1), 1 - cur, atol=1e-9), "손실 귀속 합 ≠ 1 − EPDMS"
    best_all = S.max(1)
    best_nv = np.where(d["veto"], -np.inf, S).max(1)
    best_nv = np.where(np.isfinite(best_nv), best_nv, cur)
    fix = best_all > cur + 0.05
    rep = dict(split=a.split, n=int(n), epdms=float(cur.mean() * 100), oracle_all16=float(best_all.mean() * 100),
               oracle_nonveto=float(best_nv.mean() * 100), loss_total=float((1 - cur).mean() * 100))
    # 하위 점수별 손실, 그 손실 중 16 후보 안에서 고칠 수 있는 몫(그 token 의 best − cur 를 같은 비율로 귀속)
    gain = best_all - cur
    frac = np.divide(A, np.maximum(A.sum(1, keepdims=True), 1e-12))
    rep["by_subscore"] = {c: dict(loss=float(A[:, k].mean() * 100), fixable_gain=float((frac[:, k] * gain).mean() * 100),
                                  tokens_pct=float((A[:, k] > 1e-9).mean() * 100)) for k, c in enumerate(cats)}
    # 곱 항 실패 token: 16 후보 중 곱 항을 통과하는 후보 수 분포
    mult_ok = (d["sub"][..., :4] >= 1).all(-1)
    fail_mult = ~mult_ok[ar, pick]
    k_ok = mult_ok.sum(1)
    rep["mult_fail"] = dict(rate=float(fail_mult.mean() * 100),
                            alt_exists=float((k_ok[fail_mult] > 0).mean() * 100),
                            none_of_16_pass=float((k_ok[fail_mult] == 0).mean() * 100),
                            alt_exists_nonveto=float(((mult_ok & ~d["veto"]).sum(1)[fail_mult] > 0).mean() * 100),
                            median_ok_count_among_fail=float(np.median(k_ok[fail_mult])) if fail_mult.any() else None)
    for k, c in enumerate(["nc", "dac", "ddc", "tlc"]):
        f = d["sub"][ar, pick, k] < 1
        okc = (d["sub"][..., k] >= 1)
        rep["mult_fail"][c] = dict(rate=float(f.mean() * 100), alt_pass_same=float((okc.sum(1)[f] > 0).mean() * 100) if f.any() else None,
                                   alt_pass_all_mult=float((k_ok[f] > 0).mean() * 100) if f.any() else None,
                                   risk_flagged=float((risk[ar, pick][f] >= rule["params"]["tau"]).mean() * 100) if f.any() else None)
    # 위험 헤드가 실패를 얼마나 잡는가(현재 선택의 위험 분포)
    # token 유형별
    ego_v = np.hypot(d["ego"][:, 3], d["ego"][:, 4])
    groups = dict(
        speed={"정지(<0.5 m/s)": ego_v < 0.5, "저속(0.5–5)": (ego_v >= 0.5) & (ego_v < 5), "중속(5–10)": (ego_v >= 5) & (ego_v < 10), "고속(≥10)": ego_v >= 10},
        cmd={f"cmd{c}": d["cmd"] == c for c in np.unique(d["cmd"])},
        prev={"직전 있음": d["prev"] >= 0, "직전 없음": d["prev"] < 0},
        ruleA={"규칙 A 교체": base != d["sel"], "그대로": base == d["sel"]},
    )
    rep["by_type"] = {}
    for gname, g in groups.items():
        rep["by_type"][gname] = {}
        for k, m in g.items():
            rep["by_type"][gname][k] = dict(share=float(m.mean() * 100), epdms=float(cur[m].mean() * 100),
                                            loss_share=float((1 - cur[m]).sum() / (1 - cur).sum() * 100),
                                            oracle_gain=float(gain[m].mean() * 100),
                                            **{f"loss_{c}": float(A[m, j].sum() / n * 100) for j, c in enumerate(cats)})
    # 상위 순위 후보: 모델 rescore 1 순위와 현재 선택이 고칠 수 있는 token 에서 best 후보 rescore 순위
    rk = np.argsort(np.argsort(-d["resc"], 1), 1)
    bi = S.argmax(1)
    rep["fixable"] = dict(rate=float(fix.mean() * 100), gain_if_fixed=float(gain[fix].mean() * 100),
                          best_rescore_rank_p50_p90=np.percentile(rk[ar, bi][fix], [50, 90]).tolist(),
                          best_is_veto=float(d["veto"][ar, bi][fix].mean() * 100))
    # 오라클 이득의 크기 분포(작은 이득이 많은지)
    rep["gain_hist"] = {f">{t}": float((gain > t).mean() * 100) for t in (0.0, 0.02, 0.05, 0.1, 0.3, 0.6)}
    rep["gain_mass_by_size"] = {f"({lo},{hi}]": float(((gain > lo) & (gain <= hi)) @ gain / n * 100)
                                for lo, hi in [(0, 0.02), (0.02, 0.05), (0.05, 0.1), (0.1, 0.3), (0.3, 1.01)]}
    json.dump(rep, open(a.out, "w"), indent=1, ensure_ascii=False)
    print(json.dumps(rep, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
