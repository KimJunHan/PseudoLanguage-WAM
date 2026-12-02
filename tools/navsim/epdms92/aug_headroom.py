# 신규(2026-11-27): 시험 시각 후보 늘리기(진행 거리 f 배) 여유 진단 — navtrain tune s0 9,002 token 만. 선택·튜닝 없음.
"""EC 를 뺀 token EPDMS(/14 식)로 원래 16 후보 오라클 vs 16 + 늘린 후보 오라클, 현재 기준 선택 c 의 늘린 판 점수를 비교한다."""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common92 import E  # noqa: E402

ROOT = "results/navsim_ec_consistency_20261123/tune_s0"


def e14(sub):
    mp = sub[..., 0] * sub[..., 1] * sub[..., 2] * sub[..., 3]
    return mp * (5 * sub[..., 4] + 5 * sub[..., 5] + 2 * sub[..., 6] + 2 * sub[..., 7]) / 14.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aug", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    s0 = np.load(os.path.join(ROOT, "score", "scores.npz"))
    tok = s0["tokens"].astype(str)
    base = e14(s0["subscores"])
    sel = s0["sel"]
    ar = np.arange(len(tok))
    rep = dict(n=len(tok), sel=float(base[ar, sel].mean() * 100), oracle16=float(base.max(1).mean() * 100), aug={})
    allc = [base]
    for p in a.aug:
        z = np.load(os.path.join(p, "score", "scores.npz"))
        assert np.array_equal(z["tokens"].astype(str), tok)
        e = e14(z["subscores"])
        allc.append(e)
        sub = z["subscores"]
        rep["aug"][p] = dict(mean16=float(e.mean() * 100), mean16_orig=float(base.mean() * 100), sel_aug=float(e[ar, sel].mean() * 100),
                             oracle16_aug=float(e.max(1).mean() * 100), oracle32=float(np.maximum(base.max(1), e.max(1)).mean() * 100),
                             ep_sel_orig=float(s0["subscores"][ar, sel, 4].mean() * 100), ep_sel_aug=float(sub[ar, sel, 4].mean() * 100),
                             mult_fail_sel_orig=float((s0["subscores"][ar, sel, :4] < 1).any(-1).mean() * 100),
                             mult_fail_sel_aug=float((sub[ar, sel, :4] < 1).any(-1).mean() * 100),
                             sel_best_of_pair=float(np.maximum(base[ar, sel], e[ar, sel]).mean() * 100))
    rep["oracle_all"] = float(np.max([x.max(1) for x in allc], 0).mean() * 100)
    json.dump(rep, open(a.out, "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
