# 신규(2026-12-03 17:0x): C2-SG 채택 규칙 A0(사전 등록 덧붙임 3) → results/c2_sg_20261203/adopt.json. 이미 있으면 거부.
#   X = {T, O} 중 3 시드 held 평균 L2 최소, A0 = R(L2, X − base) ∧ 평균 ΔCOL(X − base) ≤ 0.0001. 시드별 T/O/base 수치도 남긴다.
import hashlib
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from tools.c2_sg.decide import boot  # noqa: E402

OUT = os.path.join(ROOT, "results/c2_sg_20261203")
SEEDS = (0, 1, 2)
COL_TOL = 0.0001


def main():
    os.chdir(ROOT)
    p = os.path.join(OUT, "adopt.json")
    if os.path.exists(p):
        sys.exit("adopt.json 이미 있음")
    h, f = open(os.path.join(OUT, "adopt_rule.sha256")).read().split()[:2]
    if hashlib.sha256(open(f, "rb").read()).hexdigest() != h:
        sys.exit("adopt.py 변경됨")
    H = {(a, s): np.load(os.path.join(OUT, f"{a}_s{s}", "held.npz")) for a in ("T", "O") for s in SEEDS}
    for s in SEEDS:
        if not (H[("T", s)]["ix"] == H[("O", s)]["ix"]).all() or not np.allclose(H[("T", s)]["l2w_base"], H[("O", s)]["l2w_base"]):
            sys.exit("표본·base 불일치")
    per = {f"s{s}": {a: dict(L2=float(H[(a, s)]["l2w"].mean()), col=float(H[(a, s)]["colw"].mean())) for a in ("T", "O")} for s in SEEDS}
    for s in SEEDS:
        per[f"s{s}"]["base"] = dict(L2=float(H[("T", s)]["l2w_base"].mean()), col=float(H[("T", s)]["colw_base"].mean()))
    mL2 = {a: float(np.mean([per[f"s{s}"][a]["L2"] for s in SEEDS])) for a in ("T", "O")}
    X = min(("T", "O"), key=lambda a: (mL2[a], a != "T"))
    d = [H[(X, s)]["l2w"] - H[(X, s)]["l2w_base"] for s in SEEDS]
    sc = [H[(X, s)]["scene"] for s in SEEDS]
    means = [float(x.mean()) for x in d]
    lo, hi = boot(d, sc)
    dcol = [float(H[(X, s)]["colw"].mean() - H[(X, s)]["colw_base"].mean()) for s in SEEDS]
    r_ok = (np.mean(means) < 0) and (hi < 0 or sum(m < 0 for m in means) >= 2)
    c_ok = float(np.mean(dcol)) <= COL_TOL
    res = dict(X=X, mean_L2=mL2, dL2_seed=means, dL2_mean=float(np.mean(means)), ci95=[lo, hi], dCOL_seed=dcol, dCOL_mean=float(np.mean(dcol)),
               A0=bool(r_ok and c_ok), per_seed=per)
    json.dump(res, open(p, "w"), indent=1)
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
