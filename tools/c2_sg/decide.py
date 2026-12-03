# 신규(2026-12-03): C2-SG held 판정(사전 등록 docs/c2_student_gaussian_prereg_20261203.md §3) → results/c2_sg_20261203/verdict.json
#   이미 있으면 거부. 사전 등록 해시가 바뀌었으면 멈춘다.
import hashlib
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "results/c2_sg_20261203")
SEEDS = (0, 1, 2)
COL_TOL = 0.0001


def boot(diff_by_seed, scene_by_seed, n=10000):
    """장면 부트스트랩: 장면을 복원 추출, 3 시드 표본 기여 평균의 차이 평균 → 97.5 % 상한."""
    sc = np.unique(np.concatenate(scene_by_seed))
    rng = np.random.default_rng(0)
    per = []
    for d, s in zip(diff_by_seed, scene_by_seed):
        idx = {c: np.where(s == c)[0] for c in sc}
        per.append((np.array([d[idx[c]].sum() for c in sc]), np.array([len(idx[c]) for c in sc])))
    out = np.empty(n)
    for b in range(n):
        k = rng.integers(0, len(sc), len(sc))
        out[b] = np.mean([s_[k].sum() / c_[k].sum() for s_, c_ in per])
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def main():
    os.chdir(ROOT)
    vp = os.path.join(OUT, "verdict.json")
    if os.path.exists(vp):
        sys.exit("verdict.json 이미 있음")
    reg = open(os.path.join(OUT, "prereg.sha256")).read().split()
    for i in range(0, len(reg), 2):
        h, f = reg[i], reg[i + 1]
        if f.startswith("docs/"):
            f = os.path.join(OUT, "prereg_copy.md")     # 문서 §5 실행 기록은 덧붙임 → 고정 사본으로 검사
        if hashlib.sha256(open(f, "rb").read()).hexdigest() != h:
            sys.exit(f"사전 등록 파일 변경: {f}")
    H = {(a, s): np.load(os.path.join(OUT, f"{a}_s{s}", "held.npz")) for a in ("T", "S", "O") for s in SEEDS}
    for s in SEEDS:
        for a in ("S", "O"):
            if not (H[(a, s)]["ix"] == H[("T", s)]["ix"]).all():
                sys.exit("표본 불일치")
    res = {}

    def rule(metric, other):
        d = [H[("T", s)][metric] - H[(other, s)][metric] for s in SEEDS]
        sc = [H[("T", s)]["scene"] for s in SEEDS]
        means = [float(x.mean()) for x in d]
        lo, hi = boot(d, sc)
        ok = (np.mean(means) < 0) and (hi < 0 or sum(m < 0 for m in means) >= 2)
        return dict(seed_means=means, mean=float(np.mean(means)), ci95=[lo, hi], n_neg=int(sum(m < 0 for m in means)), pass_=bool(ok))

    def safe(other):
        d = [float(H[("T", s)]["colw"].mean() - H[(other, s)]["colw"].mean()) for s in SEEDS]
        return dict(seed=d, mean=float(np.mean(d)), pass_=bool(np.mean(d) <= COL_TOL))

    res["F1"] = rule("e_iou", "O"); res["F2"] = rule("e_iou", "S")
    sO, sS = safe("O"), safe("S")
    res["P1"] = dict(rule("l2w", "O"), safety=sO); res["P1"]["pass_"] = res["P1"]["pass_"] and sO["pass_"]
    res["P2"] = dict(rule("l2w", "S"), safety=sS); res["P2"]["pass_"] = res["P2"]["pass_"] and sS["pass_"]
    allp = all(res[k]["pass_"] for k in ("F1", "F2", "P1", "P2"))
    fut_only = res["F1"]["pass_"] and res["F2"]["pass_"] and not allp
    res["verdict"] = "PASS" if allp else ("FUTURE_ONLY" if fut_only else "FAIL")
    rep = {}
    for a in ("T", "S", "O", "NG"):
        for s in SEEDS:
            p = os.path.join(OUT, f"{a}_s{s}", "info.json")
            if os.path.exists(p):
                rep[f"{a}_s{s}"] = json.load(open(p))["held"]
    res["report"] = rep
    json.dump(res, open(vp, "w"), indent=1)
    print(json.dumps({k: (v["pass_"] if isinstance(v, dict) and "pass_" in v else v) for k, v in res.items() if k != "report"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
