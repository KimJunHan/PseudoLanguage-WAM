# 신규(2026-12-03): C2-R 선별 판정 — docs/c2_r_prereg_20261203.md §3 규칙 그대로(판정 뒤 변경 금지). 기준 = 기존 s1_B s0/1/2 보류 장면 평가.
"""사용: python tools/c2_r/decide_r.py → results/c2_r_20261203/verdict_r.json (이미 있으면 거부)"""
import hashlib
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
R = os.path.join(ROOT, "results/c2_r_20261203")
B = os.path.join(ROOT, "results/nusc_map_gap_gate_20261201")
SEEDS = (0, 1, 2)


def m(path):
    s = json.load(open(os.path.join(path, "summary.json")))
    return dict(det=s["det_mAP"], NDS=s["NDS"], map=s["map_mAP"], AMOTA=s["AMOTA"])


def boot_flog(rows_by_seed, n=10000):
    sc = sorted(set(r["scene"] for rows in rows_by_seed for r in rows))
    rng = np.random.default_rng(0); per = []
    for rows in rows_by_seed:
        d = {c: [] for c in sc}
        for r in rows:
            d[r["scene"]].append(r["e_mf"] - r["e_copy_prev"])
        per.append((np.array([sum(d[c]) for c in sc]), np.array([len(d[c]) for c in sc])))
    out = np.empty(n)
    for b in range(n):
        k = rng.integers(0, len(sc), len(sc))
        out[b] = np.mean([s_[k].sum() / max(c_[k].sum(), 1) for s_, c_ in per])
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def main():
    os.chdir(ROOT)
    vp = os.path.join(R, "verdict_r.json")
    if os.path.exists(vp):
        sys.exit("verdict_r.json 이미 있음")
    for ln in open(os.path.join(R, "prereg.sha256")).read().splitlines():
        h, f = ln.split()
        if f.startswith("docs/"):
            f = os.path.join(R, "prereg_copy.md")
        if hashlib.sha256(open(f, "rb").read()).hexdigest() != h:
            sys.exit(f"사전 등록 파일 변경: {f}")
    X = [m(os.path.join(R, f"eval_R_s{s}")) for s in SEEDS]
    Bm = [m(os.path.join(B, f"eval_s1_B_s{s}")) for s in SEEDS]
    D = {k: [X[i][k] - Bm[i][k] for i in range(3)] for k in ("det", "NDS", "map", "AMOTA")}
    imp = {k: bool(np.mean(D[k]) > 0 and sum(x > 0 for x in D[k]) >= 2) for k in ("det", "NDS", "map")}
    noninf = bool(np.mean(D["det"]) >= -0.005 and np.mean(D["NDS"]) >= -0.005)
    I = bool(noninf and any(imp.values()))
    rows = [[json.loads(l) for l in open(os.path.join(R, f"eval_R_s{s}", "flog.jsonl"))] for s in SEEDS]
    rows = [[r for r in rr if r["valid"] > 0] for rr in rows]
    fm = [float(np.mean([r["e_mf"] - r["e_copy_prev"] for r in rr])) for rr in rows]
    lo, hi = boot_flog(rows)
    F = bool(np.mean(fm) < 0 and (hi < 0 or sum(x < 0 for x in fm) >= 2))
    v = dict(I=I, noninferior=noninf, improved=imp, delta=D, raw=dict(R=X, B=Bm), F=F, F_seed=fm, F_ci95=[lo, hi],
             F_n=[len(r) for r in rows], PASS=I, note="PASS = 인지 관문 I. F 는 '미래 장면 예측' 주장 조건(F 불통과면 주장하지 않음)")
    json.dump(v, open(vp, "w"), indent=1)
    print(json.dumps(dict(PASS=I, noninferior=noninf, improved=imp, F=F, F_seed=fm), ensure_ascii=False))


if __name__ == "__main__":
    main()
