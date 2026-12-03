# 신규(2026-12-03, 진단 "2번"): 오라클 갈래 OR1..OR5 의 보류 특징 예측 오차 Δ vs T·O (시드 0 짝, 장면 부트스트랩 95 % CI, 10,000 회, 난수 0). 관문 아님.
"""사용: python tools/c2_temporal/oracle_table.py <f0_dir> <oracle_dir>  → <oracle_dir>/oracle_table.json"""
import json, os, sys
import numpy as np


def boot(d, scene, nb=10000):
    ok = np.isfinite(d); d, scene = d[ok], scene[ok]
    sc = np.unique(scene); idx = {c: np.where(scene == c)[0] for c in sc}
    s = np.array([d[idx[c]].sum() for c in sc]); n = np.array([len(idx[c]) for c in sc])
    rng = np.random.default_rng(0); b = np.empty(nb)
    for i in range(nb):
        j = rng.integers(0, len(sc), len(sc)); b[i] = s[j].sum() / n[j].sum()
    return float(d.mean()), [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def main():
    f0, od = sys.argv[1], sys.argv[2]
    ld = lambda d, a: np.load(os.path.join(d, f"{a}_s0", "held_err.npz"))   # noqa: E731
    T, O = ld(f0, "T"), ld(f0, "O")
    out = {}
    for v in ("OR1", "OR2", "OR3", "OR4", "OR5"):
        p = os.path.join(od, f"{v}_s0", "held_err.npz")
        if not os.path.exists(p):
            continue
        X = ld(od, v); assert (X["pairs"] == T["pairs"]).all()
        out[v] = {key: dict(vs_T=boot(X[key] - T[key], X["scene"]), vs_O=boot(X[key] - O[key], X["scene"]), mean=float(np.nanmean(X[key])))
                  for key in ("all", "obj", "map")}
    out["ref"] = {k: dict(T=float(np.nanmean(T[k])), O=float(np.nanmean(O[k])), T_minus_O=boot(T[k] - O[k], T["scene"])) for k in ("all", "obj", "map")}
    json.dump(out, open(os.path.join(od, "oracle_table.json"), "w"), indent=1)
    for v, r in out.items():
        if v != "ref":
            print(v, {k: (round(r[k]["vs_T"][0], 5), [round(x, 5) for x in r[k]["vs_T"][1]], round(r[k]["vs_O"][0], 5)) for k in r})
    print("ref", {k: (round(v["T_minus_O"][0], 5), [round(x, 5) for x in v["T_minus_O"][1]]) for k, v in out["ref"].items()})


if __name__ == "__main__":
    main()
