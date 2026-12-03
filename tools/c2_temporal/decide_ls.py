# 신규(2026-12-03): C2-LS 판정 — docs/c2_longstatic_prereg_20261203.md §3 규칙 그대로(판정 뒤 변경 금지).
"""사용: python tools/c2_temporal/decide_ls.py results/c2_ls_20261203 → verdict_ls.json"""
import json, os, sys
import numpy as np

SEEDS = (0, 1, 2)
PRIMARY = ("far", "static", "map")


def metric(d, arm, s):
    sm = json.load(open(os.path.join(d, f"eval_{arm}_s{s}", "summary.json")))
    sub = json.load(open(os.path.join(d, f"eval_{arm}_s{s}", "subset_ap.json")))
    return dict(far=sub["far"]["mAP"], static=sub["static"]["mAP"], map=sm["map_mAP"], NDS=sm["NDS"], det=sm["det_mAP"], AMOTA=sm["AMOTA"])


def main():
    d = sys.argv[1]
    M = {a: [metric(d, a, s) for s in SEEDS] for a in ("T", "S", "O")}
    def rule(a, b, k):
        dl = [M[a][i][k] - M[b][i][k] for i in range(3)]
        return dict(per_seed=dl, mean=float(np.mean(dl)), n_pos=int(sum(x > 0 for x in dl)), passed=bool(np.mean(dl) > 0 and sum(x > 0 for x in dl) >= 2))
    R = {k: dict(TO=rule("T", "O", k), TS=rule("T", "S", k)) for k in PRIMARY + ("NDS", "det", "AMOTA")}
    eff = [k for k in PRIMARY if R[k]["TO"]["passed"]]
    attr = [k for k in eff if R[k]["TS"]["passed"]]
    noninf = R["NDS"]["TO"]["mean"] >= -0.005 and R["det"]["TO"]["mean"] >= -0.005
    v = dict(effect_metrics=eff, attributed_metrics=attr, noninferior=bool(noninf), PASS=bool(attr and noninf), raw=M, rules=R)
    json.dump(v, open(os.path.join(d, "verdict_ls.json"), "w"), indent=1)
    print(json.dumps(dict(PASS=v["PASS"], effect=eff, attributed=attr, noninferior=noninf)))


if __name__ == "__main__":
    main()
