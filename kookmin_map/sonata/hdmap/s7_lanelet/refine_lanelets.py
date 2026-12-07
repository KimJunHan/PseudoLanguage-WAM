"""7단계: 기존 Lanelet2 OSM(정사영상+bag 도로망)의 좌/우 경계선을 라이다 벡터(road_boundary kind=curb/obstacle, lane_divider)에 맞춰 보정.
  기본은 바깥쪽(right) 경계만 연석에 맞추고 안쪽(도로 중앙) 경계는 둔다(도로 폭이 OSM 의 고정 차로폭과 다르므로).  각 경계 way 의 노드마다 법선 방향 ±max_off 안의 가장 가까운 라이다 선까지의 부호 있는 횡 오프셋을 재고, way 단위로 중앙값 평활(±win 노드) 후
  지지율(support ≥ min_support) 인 way 만 이동. way 의 첫/끝 노드(다른 lanelet 과 공유)는 고정.
  sonata/slam/.venv/bin/python refine_lanelets.py IN.osm vectors.gpkg OUT_DIR [--max_off 2.5 --win 4 --min_support 0.5 --roles right --kinds curb --w_min 2.8 --w_max 4.5 --dev_max 0.5]
출력: lanelet2_map.osm (보정본), refine_report.csv, lanelets_refined.gpkg (left/right/center 선, QGIS 검수용)"""
import sys, os, argparse, csv, numpy as np, xml.etree.ElementTree as ET
from pyproj import Transformer
from shapely.geometry import LineString, Point
from shapely.strtree import STRtree
import geopandas as gpd
ap = argparse.ArgumentParser(); ap.add_argument("osm"); ap.add_argument("gpkg"); ap.add_argument("out")
ap.add_argument("--max_off", type=float, default=2.5); ap.add_argument("--win", type=int, default=4); ap.add_argument("--min_support", type=float, default=0.5); ap.add_argument("--roles", default="right", help="보정할 경계 역할 (우측통행: 바깥쪽 = right). 둘 다면 left,right")
ap.add_argument("--kinds", default="curb", help="맞출 라이다 선 종류 (road_boundary.kind; 쉼표 구분, lane_divider 도 가능)"); ap.add_argument("--w_min", type=float, default=2.8); ap.add_argument("--w_max", type=float, default=4.5)
ap.add_argument("--dev_max", type=float, default=0.5, help="평활 프로파일에서 이보다 벗어난 노드 오프셋은 버림")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
fwd = Transformer.from_crs("EPSG:4326", "EPSG:5186", always_xy=True); inv = Transformer.from_crs("EPSG:5186", "EPSG:4326", always_xy=True)
tree = ET.parse(a.osm); root = tree.getroot()
nodes = {n.get("id"): n for n in root.iter("node")}
xy = {k: np.array(fwd.transform(float(n.get("lon")), float(n.get("lat")))) for k, n in nodes.items()}
ways = {w.get("id"): [nd.get("ref") for nd in w.findall("nd")] for w in root.iter("way")}
bound_ways = {}; lanelets = []
for r in root.iter("relation"):
    tags = {t.get("k"): t.get("v") for t in r.findall("tag")}
    if tags.get("type") != "lanelet": continue
    mem = {m.get("role"): m.get("ref") for m in r.findall("member")}; lanelets.append((r.get("id"), mem.get("left"), mem.get("right")))
    for role in ("left", "right"): bound_ways[mem[role]] = role
# 라이다 선: curb/obstacle 경계 + lane_divider
ref = []
kinds = a.kinds.split(",")
for layer, flt in (("road_boundary", lambda d: d["kind"].isin(kinds)), ("lane_divider", lambda d: np.ones(len(d), bool) if "lane_divider" in kinds else np.zeros(len(d), bool))):
    try: d = gpd.read_file(a.gpkg, layer=layer)
    except Exception: continue
    d = d[flt(d)]; ref += [g for g in d.geometry if g.length >= 1.0]
way_role_pair = {}   # right way → 같은 lanelet 의 left way (폭 제한용)
for lid, Lw, Rw in lanelets: way_role_pair[Rw] = Lw; way_role_pair[Lw] = Rw
st = STRtree(ref); print(f"기준 선 {len(ref)} 개, 경계 way {len(bound_ways)} 개")
# 노드 공유 수(첫/끝 외에도 공유되면 고정)
use = {}
for w, nds in ways.items():
    for n in nds: use[n] = use.get(n, 0) + 1
report = []; new_xy = dict(xy)
for wid, role in bound_ways.items():
    if role not in a.roles.split(","): continue
    nds = ways[wid]; P = np.array([xy[n] for n in nds]); n = len(P)
    if n < 3: continue
    d = np.gradient(P, axis=0); d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9); nrm = np.c_[-d[:, 1], d[:, 0]]   # 왼쪽 법선
    off = np.full(n, np.nan)
    for i in range(n):
        seg = LineString([P[i] - nrm[i] * a.max_off, P[i] + nrm[i] * a.max_off])
        best = None
        for j in st.query(seg):
            g = ref[j]
            if not g.intersects(seg): continue
            q = g.intersection(seg); pts = [q] if q.geom_type == "Point" else [p for p in getattr(q, "geoms", []) if p.geom_type == "Point"]
            for p in pts:
                o = float((np.array(p.coords[0]) - P[i]) @ nrm[i])
                if best is None or abs(o) < abs(best): best = o
        off[i] = best if best is not None else np.nan
    # 폭 제한: 짝 경계(left) 까지 거리가 [w_min, w_max] 를 벗어나게 하는 오프셋은 버림
    other = LineString([xy[k] for k in ways[way_role_pair[wid]]]) if wid in way_role_pair else None
    if other is not None:
        for i in range(n):
            if np.isfinite(off[i]):
                wdt = other.distance(Point(P[i] + nrm[i] * off[i]))
                if wdt < a.w_min or wdt > a.w_max: off[i] = np.nan
    sup = np.isfinite(off).mean()
    sm = np.full(n, np.nan)
    for i in range(n):
        w = off[max(0, i - a.win): i + a.win + 1]; w = w[np.isfinite(w)]
        if len(w) >= 2: sm[i] = np.median(w)
    dev = np.abs(off - sm); off[dev > a.dev_max] = np.nan          # 평활 프로파일에서 튀는 노드 제거 후 재평활
    sm = np.full(n, np.nan)
    for i in range(n):
        w = off[max(0, i - a.win): i + a.win + 1]; w = w[np.isfinite(w)]
        if len(w) >= 2: sm[i] = np.median(w)
    moved = 0
    if sup >= a.min_support:
        # 비어 있는 곳은 선형 보간(양끝 밖은 0 으로 수렴), 양끝 공유 노드는 고정
        ok = np.isfinite(sm)
        if ok.sum() >= 2:
            idx_ok = np.nonzero(ok)[0]; sm = np.interp(np.arange(n), np.r_[0, idx_ok, n - 1], np.r_[0.0, sm[ok], 0.0]) if (idx_ok[0] > 0 or idx_ok[-1] < n - 1) else np.interp(np.arange(n), idx_ok, sm[ok])
        for i in range(n):
            if i in (0, n - 1) or use[nds[i]] > 1 or not np.isfinite(sm[i]): continue
            cand = P[i] + nrm[i] * sm[i]
            if other is not None and not (a.w_min <= other.distance(Point(cand)) <= a.w_max): continue
            new_xy[nds[i]] = cand; moved += 1
    report.append(dict(way=wid, role=role, nodes=n, support=round(float(sup), 2), med_off=round(float(np.nanmedian(off)), 3) if np.isfinite(off).any() else "", max_abs=round(float(np.nanmax(np.abs(off))), 3) if np.isfinite(off).any() else "", moved=moved))
for k, p in new_xy.items():
    if np.any(p != xy[k]):
        lon, lat = inv.transform(p[0], p[1]); nodes[k].set("lat", f"{lat:.9f}"); nodes[k].set("lon", f"{lon:.9f}")
tree.write(f"{a.out}/lanelet2_map.osm", encoding="utf-8", xml_declaration=True)
with open(f"{a.out}/refine_report.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(report[0].keys())); w.writeheader(); w.writerows(report)
rows = []
for lid, L, R in lanelets:
    l = np.array([new_xy[n] for n in ways[L]]); r = np.array([new_xy[n] for n in ways[R]]); l0 = np.array([xy[n] for n in ways[L]]); r0 = np.array([xy[n] for n in ways[R]])
    rows += [dict(geometry=LineString(l), lanelet=lid, part="left"), dict(geometry=LineString(r), lanelet=lid, part="right"), dict(geometry=LineString(l0), lanelet=lid, part="left_orig"), dict(geometry=LineString(r0), lanelet=lid, part="right_orig")]
g = gpd.GeoDataFrame(rows, crs="EPSG:5186"); out = f"{a.out}/lanelets_refined.gpkg"
if os.path.exists(out): os.remove(out)
for part in ("left", "right", "left_orig", "right_orig"): g[g["part"] == part].to_file(out, layer=part, driver="GPKG")
mv = [r for r in report if r["moved"]]; print(f"way {len(report)} 중 이동 {len(mv)} (지지율≥{a.min_support}); 이동 way 중앙 오프셋 중앙값 {np.median([abs(float(r['med_off'])) for r in mv if r['med_off'] != '']):.2f} m" if mv else "이동 없음")
