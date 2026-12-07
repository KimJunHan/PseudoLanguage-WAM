"""Kookmin_carla_3d lanelet 중심선 경사 통계 (10 m 창, 1 m 간격 표본) → paper/stats_grade.json
  (sv 컨테이너) python3 sonata/hdmap/paper/_grade_stats.py"""
import re, json, numpy as np, lanelet2
from lanelet2.projection import UtmProjector
from lanelet2.io import Origin
m = lanelet2.io.load("/root/autoware_data/maps/Kookmin_carla_3d/lanelet2_map.osm", UtmProjector(Origin(37.611848630, 126.995243132)))
seg = {}; zfl = {}
for l in m.laneletLayer:
    n = l.attributes["name"] if "name" in l.attributes else ""
    P = np.array([[p.x, p.y, p.z] for p in l.centerline])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1))]
    if s[-1] < 3: continue
    mm = re.match(r"^(B\d)_", n)
    cat = "campus" if not mm else mm.group(1) + ("_ramp" if re.search(r"entry|exit", n) else "_floor")
    if cat.endswith("_floor"): zfl.setdefault(cat, []).append(np.median(P[:, 2]))
    u = np.arange(0, s[-1] + 1e-6, 1.0); z = np.interp(u, s, P[:, 2]); w = min(10, len(u) - 1)
    g = np.abs(z[w:] - z[:-w]) / w * 100
    seg.setdefault(cat, []).append(g)
bins = [0, 1, 3, 6, 10, 1e9]; lab = ["<1", "1-3", "3-6", "6-10", ">10"]
res = {}
for k, v in sorted(seg.items()):
    g = np.concatenate(v); h = np.histogram(g, bins)[0] / len(g)
    res[k] = dict(n_ll=len(v), samples=int(len(g)), median=round(float(np.median(g)), 2), p90=round(float(np.percentile(g, 90)), 1),
                  p99=round(float(np.percentile(g, 99)), 1), hist={a: round(float(b), 3) for a, b in zip(lab, h)})
    if k in zfl: res[k]["floor_z"] = round(float(np.median(zfl[k])), 2)
json.dump(res, open("/workspace/sv/sonata/hdmap/paper/stats_grade.json", "w"), indent=1)
for k, r in res.items(): print(k, r)
