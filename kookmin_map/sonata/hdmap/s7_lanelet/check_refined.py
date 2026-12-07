"""보정 lanelet 자동 검수: 차로폭 범위, 좌/우 경계 교차·자기교차, 우측 경계가 v4 drivable 안/밖 어디에 있는지, 이동량.
  sonata/slam/.venv/bin/python check_refined.py lanelets_refined.gpkg vectors.gpkg refine_report.csv OUT.csv"""
import sys, csv, numpy as np, geopandas as gpd
from shapely.geometry import LineString, Polygon, Point
from shapely.ops import unary_union
lg, vg, rep, out = sys.argv[1:5]
L = {p: gpd.read_file(lg, layer=p) for p in ("left", "right", "left_orig", "right_orig")}
drv = unary_union(gpd.read_file(vg, layer="drivable").geometry)
R = {r["way"]: r for r in csv.DictReader(open(rep))}
rows = []; bad = []
for i in range(len(L["left"])):
    lid = L["left"].iloc[i]["lanelet"]; l, r = L["left"].iloc[i].geometry, L["right"][L["right"]["lanelet"] == lid].iloc[0].geometry
    l0, r0 = L["left_orig"].iloc[i].geometry, L["right_orig"][L["right_orig"]["lanelet"] == lid].iloc[0].geometry
    lp, rp = np.asarray(l.coords), np.asarray(r.coords)
    # 폭: 우측 경계 각 점에서 좌측 선까지 거리
    w = np.array([l.distance(Point(p)) for p in rp]); w0 = np.array([l0.distance(Point(p)) for p in np.asarray(r0.coords)])
    poly = Polygon(np.vstack([lp, rp[::-1]])); valid = poly.is_valid and l.is_simple and r.is_simple and not l.crosses(r)
    # 우측 경계 점이 drivable 밖으로 얼마나 (양수 = 밖)
    dout = np.array([(-drv.distance(Point(p)) if drv.contains(Point(p)) else drv.exterior.distance(Point(p)) if drv.geom_type == "Polygon" else min(g.exterior.distance(Point(p)) for g in drv.geoms)) for p in rp])
    inside = np.array([drv.contains(Point(p)) for p in rp])
    mv = np.array([r0.distance(Point(p)) for p in rp]).max()
    rows.append(dict(lanelet=lid, w_min=round(w.min(), 2), w_max=round(w.max(), 2), w0_med=round(np.median(w0), 2), w_med=round(np.median(w), 2), valid=valid, right_inside_frac=round(inside.mean(), 2), right_out_max=round(dout.max(), 2), moved_max=round(mv, 2)))
    if not valid or w.min() < 2.5 or w.max() > 7.0: bad.append(lid)
with open(out, "w", newline="") as f:
    wri = csv.DictWriter(f, fieldnames=list(rows[0].keys())); wri.writeheader(); wri.writerows(rows)
W = np.array([[r["w_min"], r["w_max"], r["w_med"]] for r in rows]); print(f"lanelet {len(rows)}: 폭 중앙값 {np.median(W[:,2]):.2f} m (min {W[:,0].min():.2f}, max {W[:,1].max():.2f}), 유효하지 않음/폭 이상: {bad}")
mvd = [r for r in rows if r["moved_max"] > 0.05]; print(f"이동 lanelet {len(mvd)}: 우측 경계 drivable 안 비율 중앙 {np.median([r['right_inside_frac'] for r in mvd]):.2f}, 밖 최대 {max(r['right_out_max'] for r in mvd):.2f} m")
print("미이동 lanelet 우측 경계 drivable 안 비율 중앙 %.2f" % np.median([r["right_inside_frac"] for r in rows if r["moved_max"] <= 0.05]))
