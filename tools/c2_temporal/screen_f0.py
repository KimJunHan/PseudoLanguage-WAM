# 신규(2026-12-03, C2-T F0 관문 판정): docs/c2_map_prereg_20261203.md §4.1 규칙을 그대로 계산한다(결과를 본 뒤 규칙 변경 금지).
"""사용: python tools/c2_temporal/screen_f0.py <out_dir>  → <out_dir>/screen_f0.json"""
import json, os, sys
import numpy as np

SEEDS = (0, 1, 2)
NB, RNG = 10000, 0


def load(out, arm, s):
    z = np.load(os.path.join(out, f"{arm}_s{s}", "held_err.npz"))
    return z


def rule(out, a, b, key):
    """Δ = err(a) − err(b) (음수 = a 가 나음). 반환: 시드별 평균, 시드 평균, 장면 부트스트랩 95 % 상한(시드 평균 쌍별 Δ), 통과."""
    per, D = [], []
    for s in SEEDS:
        za, zb = load(out, a, s), load(out, b, s)
        assert (za["pairs"] == zb["pairs"]).all()
        d = za[key] - zb[key]; D.append(d); per.append(float(np.nanmean(d)))
    d = np.nanmean(np.stack(D), 0); scene = load(out, a, 0)["scene"]
    ok = np.isfinite(d); d, scene = d[ok], scene[ok]
    sc = np.unique(scene); idx = {c: np.where(scene == c)[0] for c in sc}
    sums = np.array([d[idx[c]].sum() for c in sc]); cnt = np.array([len(idx[c]) for c in sc])
    rng = np.random.default_rng(RNG); bs = np.empty(NB)
    for i in range(NB):
        j = rng.integers(0, len(sc), len(sc)); bs[i] = sums[j].sum() / cnt[j].sum()
    mean = float(np.mean(per)); hi = float(np.percentile(bs, 97.5)); lo = float(np.percentile(bs, 2.5))
    n_imp = int(sum(p < 0 for p in per))
    passed = bool(mean < 0 and (hi < 0 or n_imp >= 2))
    return dict(per_seed=per, mean=mean, ci95=[lo, hi], seeds_improved=n_imp, passed=passed)


def main():
    out = sys.argv[1]
    R = {}
    for key in ("all", "obj", "map"):
        R[key] = {f"{a}-{b}": rule(out, a, b, key) for a, b in (("T", "O"), ("T", "S"), ("T", "NF"), ("NF", "O"), ("S", "O"))}
    # 참고: 학습 없는 기준(복사)과 비교
    R["ref_copy"] = {arm: float(np.mean([np.nanmean(load(out, arm, s)["all"] - load(out, arm, s)["copy_all"]) for s in SEEDS])) for arm in ("T", "NF", "S", "O")}
    f1 = R["all"]["T-O"]["passed"]; f2 = R["all"]["T-S"]["passed"]
    f3 = (R["map"]["T-O"]["mean"] <= 0) or (R["obj"]["T-O"]["mean"] <= 0)
    fut = R["all"]["T-NF"]["passed"]
    R["verdict"] = dict(F1_effect=f1, F2_teacher_attribution=f2, F3_region_not_worse=f3, F0_PASS=bool(f1 and f2 and f3),
                        future_claim=bool(f1 and f2 and f3 and fut))
    json.dump(R, open(os.path.join(out, "screen_f0.json"), "w"), indent=1)
    print(json.dumps(R["verdict"]), {k: round(v["mean"], 5) for k, v in R["all"].items()})


if __name__ == "__main__":
    main()
