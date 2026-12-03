# 신규(2026-12-03): C2-RP 계획 관문 판정 — docs/c2_rp_prereg_20261203.md §3 규칙 그대로(판정 뒤 변경 금지).
"""사용: python tools/c2_r/decide_rp.py → results/c2_rp_20261203/verdict_rp.json (이미 있으면 거부)"""
import hashlib
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
R = os.path.join(ROOT, "results/c2_rp_20261203")
SEEDS = (0, 1, 2)
KEYS = ("L2_avg", "col_avg", "det_mAP", "NDS", "map_mAP", "AMOTA")


def m(arm, s, stage):
    return {k: json.load(open(os.path.join(R, f"eval_{stage}_{arm}_s{s}", "summary.json")))[k] for k in KEYS}


def main():
    os.chdir(ROOT)
    vp = os.path.join(R, "verdict_rp.json")
    if os.path.exists(vp):
        sys.exit("verdict_rp.json 이미 있음")
    for ln in open(os.path.join(R, "prereg.sha256")).read().splitlines():
        h, f = ln.split()
        if f.startswith("docs/"):
            f = os.path.join(R, "prereg_copy.md")
        if hashlib.sha256(open(f, "rb").read()).hexdigest() != h:
            sys.exit(f"사전 등록 파일 변경: {f}")
    out = {}
    for stage in ("sft", "s2"):
        X = [m("RP", s, stage) for s in SEEDS]; B = [m("B", s, stage) for s in SEEDS]
        D = {k: [X[i][k] - B[i][k] for i in range(3)] for k in KEYS}
        l2 = bool(np.mean(D["L2_avg"]) < 0 and sum(x < 0 for x in D["L2_avg"]) >= 2)
        col = bool(np.mean(D["col_avg"]) <= 1e-4)
        per = bool(all(np.mean(D[k]) >= -0.005 for k in ("det_mAP", "NDS", "map_mAP")))
        out[stage] = dict(L2_improved=l2, col_noninferior=col, percep_noninferior=per, PASS=bool(l2 and col and per),
                          delta=D, raw=dict(RP=X, B=B))
    v = dict(PASS=out["sft"]["PASS"], primary="sft(MCMC SFT 뒤)", info_stage2=out["s2"], primary_detail=out["sft"])
    json.dump(v, open(vp, "w"), indent=1)
    print(json.dumps(dict(PASS=v["PASS"], sft={k: out["sft"][k] for k in ("L2_improved", "col_noninferior", "percep_noninferior")},
                          s2_info={k: out["s2"][k] for k in ("L2_improved", "col_noninferior", "percep_noninferior", "PASS")}), ensure_ascii=False))


if __name__ == "__main__":
    main()
