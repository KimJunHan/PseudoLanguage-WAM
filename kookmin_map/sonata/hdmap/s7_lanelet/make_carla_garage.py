"""CARLA 평지 월드에 지하주차장 '지도' 를 실제로 만든다 (지금까지는 바닥판 위 빈 땅).
  - 포장면: 주차장 lanelet(통로 aisle·교차 연결 conn·진입 entry·진출 exit) 하나마다 OpenDRIVE 도로 1개(차로 1개, 폭 = lanelet 폭),
            주차면(parking_space) 하나마다 짧은 도로 1개(폭 = 칸 폭) → 교내 xodr 뒤에 붙임
  - 주차선: 정렬된 칸 줄마다 공유 구분선 + 안쪽 끝선 한 줄 → carla_props.json "lines" (CARLA 디버그 선, 영구)
  - 기둥·벽: parking.gpkg 의 pillar / wall → "garage" 정육면체 (높이 2.4 m, 회색)
  sonata/slam/.venv/bin/python make_carla_garage.py MAP_DIR CAMPUS_XODR PARKING_GPKG
  (MAP_DIR = merge_campus_parking.py --flat 결과, 예: ~/autoware_data/maps/Kookmin_carla_parking. 다시 돌려도 CAMPUS_XODR 기준으로 새로 씀)
좌표: lanelet 노드 local_x/local_y (= 지도 프레임). xodr 관성좌표 = 지도 프레임, CARLA y = -지도 y."""
import sys, json, math, numpy as np, xml.etree.ElementTree as ET, geopandas as gpd
from pyproj import Transformer
D, XODR, GPKG = sys.argv[1].rstrip("/") + "/", sys.argv[2], sys.argv[3]
LAT0, LON0 = 37.611848630, 126.995243132
R = ET.parse(D + "lanelet2_map.osm").getroot(); tag = lambda e, k: next((t.get("v") for t in e.findall("tag") if t.get("k") == k), None)
_ll2u = Transformer.from_crs("EPSG:4326", "EPSG:32652", always_xy=True); _o = _ll2u.transform(LON0, LAT0)
def _node_xy(n):   # 주차장 노드는 local_x/local_y, 교내 노드(진입·진출이 붙은 r5 끝점 등)는 위경도 → UTM52 − 원점
    if tag(n, "local_x") is not None: return float(tag(n, "local_x")), float(tag(n, "local_y"))
    u = _ll2u.transform(float(n.get("lon")), float(n.get("lat"))); return u[0] - _o[0], u[1] - _o[1]
N = {n.get("id"): _node_xy(n) for n in R.findall("node")}
W = {w.get("id"): [nd.get("ref") for nd in w.findall("nd")] for w in R.findall("way")}
def pts(wid): return np.array([N[i] for i in W[wid]])
def resample(P, n):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; t = np.linspace(0, s[-1], n)
    return np.c_[np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])]
roads = []   # (name, centreline Nx2, width, elevation)
for r in R.findall("relation"):
    nm = tag(r, "name") or ""
    if tag(r, "type") != "lanelet" or not nm.startswith(("aisle", "conn", "entry", "exit")): continue
    b = {m.get("role"): m.get("ref") for m in r.findall("member")}
    if b.get("left") not in W or any(i not in N for i in W[b["left"]] + W[b["right"]]): continue
    L, Rr = pts(b["left"]), pts(b["right"]); Ls = np.linalg.norm(np.diff(L, axis=0), axis=1).sum()
    n = max(2, int(Ls / 1.0) + 1); L, Rr = resample(L, n), resample(Rr, n); C = (L + Rr) / 2; w = float(np.median(np.linalg.norm(L - Rr, axis=1)))
    roads.append((nm, C, w, 0.004 if nm.startswith("conn") else (0.002 if nm.startswith(("entry", "exit")) else 0.0)))
nl = len(roads); lines = []
for wy in R.findall("way"):
    if tag(wy, "type") != "parking_space" or any(i not in N for i in W[wy.get("id")]): continue
    P = pts(wy.get("id")); w = float(tag(wy, "width") or 2.5); a, b = P[0], P[-1]; d = b - a; Lg = np.linalg.norm(d)
    if Lg < 1: continue
    u = d / Lg; nrm = np.array([-u[1], u[0]]); roads.append(("stall", np.vstack([a, b]), w, 0.001))
# xodr 도로 작성
X = ET.parse(XODR); XR = X.getroot(); rid = max(int(r.get("id")) for r in XR.findall("road")) + 1000
def add_road(name, C, w, z, i):
    d = np.diff(C, axis=0); segL = np.linalg.norm(d, axis=1); keep = segL > 1e-3; C = np.vstack([C[0], C[1:][keep]]); d = np.diff(C, axis=0); segL = np.linalg.norm(d, axis=1)
    if len(segL) == 0: return
    rd = ET.SubElement(XR, "road", name=f"garage_{name}", length="%.4f" % segL.sum(), id=str(rid + i), junction="-1")
    ET.SubElement(rd, "link"); pv = ET.SubElement(rd, "planView"); s = 0.0
    for p, dd, l in zip(C[:-1], d, segL):
        g = ET.SubElement(pv, "geometry", s="%.4f" % s, x="%.4f" % p[0], y="%.4f" % p[1], hdg="%.6f" % math.atan2(dd[1], dd[0]), length="%.4f" % l); ET.SubElement(g, "line"); s += l
    ep = ET.SubElement(rd, "elevationProfile"); ET.SubElement(ep, "elevation", s="0", a="%.4f" % z, b="0", c="0", d="0")
    ET.SubElement(rd, "lateralProfile"); ln = ET.SubElement(rd, "lanes")
    ET.SubElement(ln, "laneOffset", s="0", a="%.4f" % (w / 2), b="0", c="0", d="0")             # 기준선 = 차로 중심
    sec = ET.SubElement(ln, "laneSection", s="0"); ce = ET.SubElement(sec, "center"); l0 = ET.SubElement(ce, "lane", id="0", type="none", level="false"); ET.SubElement(l0, "link")
    rt = ET.SubElement(sec, "right"); l1 = ET.SubElement(rt, "lane", id="-1", type="driving", level="false"); ET.SubElement(l1, "link")
    ET.SubElement(l1, "width", sOffset="0", a="%.4f" % w, b="0", c="0", d="0")
for i, (nm, C, w, z) in enumerate(roads): add_road(nm, C, w, z, i)
ET.indent(XR, "  "); X.write(D + "carla_map.xodr", encoding="utf-8", xml_declaration=True)
# 기둥·벽 (gpkg 5186 → 지도)
t2u = Transformer.from_crs("EPSG:5186", "EPSG:32652", always_xy=True); ox, oy = Transformer.from_crs("EPSG:4326", "EPSG:32652", always_xy=True).transform(LON0, LAT0)
loc = lambda x, y: (lambda u: (u[0] - ox, u[1] - oy))(t2u.transform(x, y))
garage, H = [], 2.4
def column(x, y, s, yaw):
    k = max(1, int(math.ceil(H / s)))
    for j in range(k): garage.append([round(x, 3), round(-y, 3), round(s / 2 + j * s, 3), round(-math.degrees(yaw), 2), round(s, 3)])
for g in gpd.read_file(GPKG, layer="pillar").geometry:
    c = g.centroid; x, y = loc(c.x, c.y); s = float(np.clip(math.sqrt(g.area), 0.4, 1.0)); column(x, y, s, 0.0)
for g in gpd.read_file(GPKG, layer="wall").geometry:
    r = g.minimum_rotated_rectangle; P = np.array([loc(*q) for q in list(r.exterior.coords)[:4]]); e1, e2 = P[1] - P[0], P[2] - P[1]
    A, B = (e1, e2) if np.linalg.norm(e1) >= np.linalg.norm(e2) else (e2, e1); Lw, Ww = np.linalg.norm(A), np.linalg.norm(B); s = float(np.clip(Ww, 0.3, 0.6))
    u = A / Lw; c0 = P.mean(0); yaw = math.atan2(u[1], u[0])
    for t in np.arange(-Lw / 2 + s / 2, Lw / 2 - s / 2 + 1e-6, s): column(c0[0] + t * u[0], c0[1] + t * u[1], s, yaw)
# 주차선: 정렬된 칸(regularize_stalls.py: row, run, inward_deg)을 연속 구간마다 — 칸 사이 구분선은 한 줄로 공유, 안쪽 끝선은 구간 전체 한 줄
SG = gpd.read_file(GPKG, layer="parking_stall")
if {"run", "inward_deg"} <= set(SG.columns):
    for _, grp in SG.groupby("run"):
        cs, us = [], []
        for g, th in zip(grp.geometry, grp.inward_deg):
            c = g.centroid; p0 = np.array(loc(c.x, c.y)); p1 = np.array(loc(c.x + math.cos(math.radians(th)), c.y + math.sin(math.radians(th))))
            cs.append(p0); us.append((p1 - p0) / np.linalg.norm(p1 - p0))
        u = np.mean(us, 0); u /= np.linalg.norm(u); r = np.array([-u[1], u[0]]); hl, hw = 2.5, 1.25
        cs = sorted(cs, key=lambda c: c @ r); chunks, cur = [], [cs[0]]
        for c in cs[1:]:
            if (c - cur[-1]) @ r > 3.0: chunks.append(cur); cur = [c]
            else: cur.append(c)
        chunks.append(cur)
        for ch in chunks:
            bnd = [ch[0] - r * hw] + [(p + q) / 2 for p, q in zip(ch[:-1], ch[1:])] + [ch[-1] + r * hw]
            for q in bnd: lines.append([*(q - u * hl), *(q + u * hl)])                     # 칸 구분선
            lines.append([*(ch[0] - r * hw + u * hl), *(ch[-1] + r * hw + u * hl)])          # 안쪽 끝선
else:
    print("경고: parking_stall 에 run/inward_deg 없음 → regularize_stalls.py 를 먼저 돌리세요 (주차선 생략)")
pj = json.load(open(D + "carla_props.json")); pj["garage"] = garage
pj["lines"] = [[round(l[0], 3), round(-l[1], 3), round(l[2], 3), round(-l[3], 3)] for l in lines]
json.dump(pj, open(D + "carla_props.json", "w"))
print(f"xodr 도로 +{len(roads)} (lanelet {nl}, 주차면 {len(roads) - nl}), 주차선 {len(lines)}, 기둥·벽 정육면체 {len(garage)}")
