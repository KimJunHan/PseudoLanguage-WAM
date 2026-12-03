# 신규(2026-12-03 17:5x): C2-SG 판정(사전 등록 덧붙임 4, 사용자 12-03 18시 결정) — T 3 시드 vs 배포 base 만.
#   PASS = R(L2, T − base) ∧ 3 시드 평균 ΔCOL(T − base) ≤ 0.0001, held 175 장면. R = 평균 방향 ∧ (장면 부트스트랩 97.5 % 상한 < 0 ∨ ≥ 2/3 시드).
#   O/S/NG 산출물은 읽지 않는다. → results/c2_sg_20261203/judge_t.json (이미 있으면 거부)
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
    p = os.path.join(OUT, "judge_t.json")
    if os.path.exists(p):
        sys.exit("judge_t.json 이미 있음")
    h, f = open(os.path.join(OUT, "judge_t_rule.sha256")).read().split()[:2]
    if hashlib.sha256(open(f, "rb").read()).hexdigest() != h:
        sys.exit("judge_t.py 변경됨")
    H = {s: np.load(os.path.join(OUT, f"T_s{s}", "held.npz")) for s in SEEDS}
    per = {f"s{s}": dict(T_L2=float(H[s]["l2w"].mean()), base_L2=float(H[s]["l2w_base"].mean()),
                         T_col=float(H[s]["colw"].mean()), base_col=float(H[s]["colw_base"].mean()),
                         T_e_iou=float(H[s]["e_iou"].mean()), copy_iou=float(H[s]["c_iou"].mean()),
                         act_L2=float(H[s]["act_l2"].mean()), n=int(len(H[s]["ix"]))) for s in SEEDS}
    d = [H[s]["l2w"] - H[s]["l2w_base"] for s in SEEDS]
    means = [float(x.mean()) for x in d]
    lo, hi = boot(d, [H[s]["scene"] for s in SEEDS])
    dcol = [float(H[s]["colw"].mean() - H[s]["colw_base"].mean()) for s in SEEDS]
    r_ok = (np.mean(means) < 0) and (hi < 0 or sum(m < 0 for m in means) >= 2)
    c_ok = float(np.mean(dcol)) <= COL_TOL
    res = dict(dL2_seed=means, dL2_mean=float(np.mean(means)), ci95=[lo, hi], n_neg=int(sum(m < 0 for m in means)),
               dCOL_seed=dcol, dCOL_mean=float(np.mean(dcol)), R=bool(r_ok), safety=bool(c_ok), PASS=bool(r_ok and c_ok), per_seed=per)
    json.dump(res, open(p, "w"), indent=1)
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
