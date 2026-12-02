# 신규(2026-12-02): TGF-P3b 보류(같은 관문, 사전 등록 docs/teacher_gaussian_p3b_20261202.md) — 원본 p3_screen.py 의 사본. TGF-P3 보류 장면 선별 판정(본 등록 §4.3, 부록 3979b8da…) + 오라클 상한 곡선 표. CPU.
import json, os, sys, time
import numpy as np

OUT = os.environ.get("TGF_OUT", "results/teacher_gauss_future_20261202")
P3 = os.path.join(OUT, "p3b"); P3BASE = os.path.join(OUT, "p3")
SEEDS = [0, 1, 2]
KEYS = ("NDS", "det_mAP", "AMOTA", "map_mAP")


def summ(tag, arm):
    p = os.path.join(P3BASE if arm == "base" else P3, f"{tag}_{arm}", "eval_dir", "summary.json")
    return json.load(open(p)) if os.path.exists(p) else None


def main():
    R = dict(seeds={}, time=time.strftime("%F %T"), addendum=json.load(open(os.path.join(P3, "prereg_p3b.json")))["sha256"])
    for s in SEEDS:
        R["seeds"][s] = {a: ({k: summ(f"Bs{s}", a)[k] for k in KEYS} if summ(f"Bs{s}", a) else None) for a in ("base", "T", "S", "O")}
    ok = all(all(R["seeds"][s][a] for a in ("base", "T", "S", "O")) for s in SEEDS)
    if ok:
        d = lambda a, b, k: np.array([R["seeds"][s][a][k] - R["seeds"][s][b][k] for s in SEEDS])  # noqa: E731
        nTO, mTO, aTO = d("T", "O", "NDS"), d("T", "O", "det_mAP"), d("T", "O", "AMOTA")
        nds_route = bool(nTO.mean() >= 0.003 and (nTO > 0).all() and mTO.mean() >= -0.001)
        amota_route = bool(aTO.mean() >= 0.005 and (aTO > 0).all())
        s1 = nds_route or amota_route
        s2 = bool((nds_route and (d("T", "S", "NDS") > 0).all()) or (amota_route and (d("T", "S", "AMOTA") > 0).all()))
        s3 = bool(all(d("T", "base", k).mean() >= -0.003 for k in ("NDS", "det_mAP", "AMOTA")))
        R.update({f"d_{a}{b}_{k}": d(a, b, k).tolist() for a, b in (("T", "O"), ("T", "S"), ("T", "base"), ("O", "base")) for k in KEYS})
        R.update(S1=s1, S2=s2, S3=s3, PASS=bool(s1 and s2 and s3))
    else:
        R["PASS"] = None
    ora = {}
    b0 = summ("Bs0", "base")
    for name in sorted(os.listdir(P3)):
        if name.startswith("Bs0_or") and name.endswith("_T") and summ(name[:-2], "T") and b0:
            ora[name[:-2]] = {k: summ(name[:-2], "T")[k] - b0[k] for k in KEYS}
    R["oracle_ceiling_vs_base_s0"] = ora
    json.dump(R, open(os.path.join(OUT, "screen_p3b.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in R.items() if k != "seeds"}, indent=1))


if __name__ == "__main__":
    main()
