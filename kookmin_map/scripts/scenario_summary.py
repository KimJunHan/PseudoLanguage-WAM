#!/usr/bin/env python3
"""logs/scenario_results.csv → 설정(tag)·시나리오별 성공률(Wilson 95% CI)·충돌률·최소 TTC·이격 (docs/scenario_metrics.md 정의)
성공: 돌발 = 충돌 없음 그리고 (min TTC ≥ 1.0 s 또는 정지 후 min gap ≥ 1.0 m), 회피 불가(발동 시 정지거리 밖) 는 분모에서 뺌
      공사 = 충돌 없음 그리고 통과(passed) 그리고 구간 시간 ≤ 60 s(정체 아님)
  python3 scripts/scenario_summary.py [csv]"""
import csv, math, sys
from collections import defaultdict
POP = {"ped_occluded", "bike_occluded", "scooter_cutin", "ped_dart", "moto_cross", "bike_slow"}
def wilson(k, n, z=1.96):
    if n == 0: return (0, 0)
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)
rows = list(csv.DictReader(open(sys.argv[1] if len(sys.argv) > 1 else "logs/scenario_results.csv")))
G = defaultdict(list)
for r in rows:
    if r["result"] in ("ego_respawn", "exit"): continue          # 무효 (리스폰·중단)
    G[(r.get("tag", ""), r["kind"])].append(r)
def ok(r):
    col = r["collided"] == "1"
    if r["kind"] in POP:
        return not col and (float(r["min_ttc_s"]) >= 1.0 or (r["stopped"] == "1" and float(r["min_gap_m"]) >= 1.0))
    return not col and r["result"] == "passed" and float(r["duration_s"]) <= 60
print(f"{'tag':10s} {'scenario':22s} {'n':>3s} {'SR':>6s} {'95% CI':>13s} {'coll':>5s} {'minTTC':>7s} {'mingap':>7s} {'unavoid':>7s}")
tot = defaultdict(lambda: [0, 0])
for (tag, kind), rs in sorted(G.items()):
    ev = [r for r in rs if r.get("avoidable", "1") == "1" or kind not in POP]
    k = sum(ok(r) for r in ev); n = len(ev); lo, hi = wilson(k, n)
    tot[tag][0] += k; tot[tag][1] += n
    med = lambda xs: sorted(xs)[len(xs) // 2] if xs else float("nan")
    print(f"{tag:10s} {kind:22s} {n:3d} {k / max(n, 1):6.0%} [{lo:4.0%},{hi:4.0%}] {sum(r['collided'] == '1' for r in rs) / len(rs):5.0%} "
          f"{med([float(r['min_ttc_s']) for r in rs]):7.2f} {med([float(r['min_gap_m']) for r in rs]):7.2f} {len(rs) - n:7d}")
for tag, (k, n) in tot.items(): lo, hi = wilson(k, n); print(f"{tag:10s} {'== 전체':22s} {n:3d} {k / max(n, 1):6.0%} [{lo:4.0%},{hi:4.0%}]")
