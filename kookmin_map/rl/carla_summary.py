"""CARLA 폐루프 결과 폴더 요약 (표준 라이브러리만): 정책 계열별 성공·충돌·시간 초과·CARLA 접촉, 시나리오별 성공률.
  python3 rl/carla_summary.py logs/carla_rl logs/carla_rl_shield ...   → stdout (+ import 해서 summarize(dir) 사용)"""
import csv, glob, os, re, sys, collections


def fam_of(p):
    return re.sub(r"_s\d+$", "", p.replace("__", ":"))


def summarize(d):
    R = collections.defaultdict(list)
    for f in glob.glob(os.path.join(d, "*.csv")):
        for r in csv.DictReader(open(f)): R[fam_of(r["policy"])].append(r)
    out = {}
    for fam, rows in R.items():
        n = len(rows); k = collections.defaultdict(list)
        for r in rows: k[r["kind"]].append(r["success"] == "1")
        out[fam] = dict(n=n, seeds=len({r["policy"] for r in rows}), sr=sum(r["success"] == "1" for r in rows) / n,
                        coll=sum(r["collided"] == "1" for r in rows) / n, timeout=sum(r["success"] == "0" and r["collided"] == "0" for r in rows) / n,
                        contact=sum(r["carla_col"] == "1" for r in rows) / n, kind={a: sum(b) / len(b) for a, b in k.items()})
    return out


if __name__ == "__main__":
    for d in sys.argv[1:]:
        for fam, s in summarize(d).items():
            print(f"{d:24s} {fam:45s} n {s['n']:3d} SR {s['sr'] * 100:5.1f} coll {s['coll'] * 100:4.1f} TO {s['timeout'] * 100:4.1f} contact {s['contact'] * 100:4.1f} | " + " ".join(f"{a[:6]} {b * 100:.0f}" for a, b in s["kind"].items()))
