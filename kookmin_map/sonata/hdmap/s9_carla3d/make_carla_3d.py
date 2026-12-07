"""CARLA 국민대 월드에 실제 높이를 넣는다 (지금까지 Kookmin_carla 는 평지).
입력: 교내 평지 CARLA 지도(Kookmin_carla: carla_map.xodr + carla_props.json), 다층 Autoware 지도(Kookmin_campus_garage, 실제 z),
      층별 기둥·벽(garage_obstacles.json, garage_obstacles.py 출력)
출력: OUT/{carla_map.xodr, carla_props.json, lanelet2_map.osm, map_projector_info.yaml, layers/}
  - 교내 도로: Osm2Odr xodr 그대로(교차로 형상 유지) + elevationProfile = 교내 lanelet 중심선 z 로 만든 높이장(선형 보간)을 5 m 간격 3차 Hermite 로
  - 지하주차장 B1·B2·B3: lanelet(통로·교차·진입·진출·회차) 하나마다 도로 1개(lanelet 중심선 z 를 1 m 간격 선형으로), 주차면마다 짧은 도로(층 높이)
                       기둥·벽은 층 바닥 높이에 2.4 m, 주차선은 층 높이 + 3 cm (lines 에 z 추가)
  - 도로 밖 땅: 평지 바닥판(100 m) 대신 8 m 정육면체 타일, 윗면 = 높이장 − 0.1 m, 경사에 맞춰 기울임. 주차장 평면 범위는 아래 슬래브가 덮음
  - 주차장 슬래브 (정육면체만 쓸 수 있어 두께 = 정육면체 크기, 4 m 칸마다 두께만 한 정육면체를 촘촘히):
      층 사이 천장: 위층 바닥 − 슬래브(0.45 m) ~ 위층 바닥 (평면 두 장), 맨 위 지붕: 그 층 바닥 + 3.3 m ~ 지상면(교내 점군: 칸마다 낮은 10% 높이 → B1 위 운동장·농구장),
      바닥: 아래층이 없는 곳(B3 전체 등)은 층 바닥 밑 4 m. 경사로·도로가 지나가는 칸(차 높이 2.2 m 와 겹침)은 뚫음
  - 건물: 건물마다 바닥 아래 땅 높이(최저)만큼 올림/내림, 펜스 등 소품도 땅 높이로
좌표: xodr 관성좌표 = 지도 프레임, CARLA y = -지도 y. CARLA z = 지도 z (ego 위치를 psim z 그대로 비출 수 있음).
  (sv 컨테이너, ROS + hipad venv) python3 sonata/hdmap/s9_carla3d/make_carla_3d.py [--out /root/autoware_data/maps/Kookmin_carla_3d]"""
import argparse, json, math, os, re, shutil, numpy as np, xml.etree.ElementTree as ET, carla, lanelet2
from lanelet2.projection import UtmProjector
from lanelet2.io import Origin
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
from shapely.geometry import Polygon, Point, LineString
from shapely.ops import unary_union
M = "/root/autoware_data/maps/"
ap = argparse.ArgumentParser(); ap.add_argument("--flat", default=M + "Kookmin_carla"); ap.add_argument("--ll", default=M + "Kookmin_campus_garage")
ap.add_argument("--obst", default="/workspace/sv/sonata/hdmap/s9_carla3d/garage_obstacles.json"); ap.add_argument("--out", default=M + "Kookmin_carla_3d")
ap.add_argument("--tile", type=float, default=8.0); ap.add_argument("--res_near", type=float, default=0.15); ap.add_argument("--res_far", type=float, default=0.4)
ap.add_argument("--min_tile", type=float, default=4.0, help="땅 타일 최소 크기 (m). 2 m 면 타일 수가 1.8 만 개라 CARLA 그리기 호출이 많아 fps 저하 (2026-12-02)"); ap.add_argument("--pcd", default=M + "Kookmin/pointcloud_map.pcd")
ap.add_argument("--slab", type=float, default=0.45, help="층 사이 슬래브 두께 (m): 천장 = 위층 바닥 − 이 값"); ap.add_argument("--roof_clear", type=float, default=3.3, help="맨 위층 바닥→지붕 아랫면 (m)"); ap.add_argument("--cell", type=float, default=4.0); a = ap.parse_args()
O = a.out.rstrip("/") + "/"; os.makedirs(O, exist_ok=True)
lm = lanelet2.io.load(a.ll + "/lanelet2_map.osm", UtmProjector(Origin(37.611848630, 126.995243132)))
nm = lambda l: l.attributes["name"] if "name" in l.attributes else ""
isg = lambda n: re.match(r"^B\d_", n) is not None
def cl(l, step=1.0):
    P = np.array([[p.x, p.y, p.z] for p in l.centerline]); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1))]
    u = np.linspace(0, s[-1], max(2, int(s[-1] / step) + 1)); return np.array([np.interp(u, s, P[:, k]) for k in range(3)]).T
# 1) 높이장: 교내 lanelet 중심선
CP = np.vstack([cl(l) for l in lm.laneletLayer if not isg(nm(l))])
lin, near = LinearNDInterpolator(CP[:, :2], CP[:, 2]), NearestNDInterpolator(CP[:, :2], CP[:, 2])
def hz(x, y):
    x, y = np.atleast_1d(x).astype(float), np.atleast_1d(y).astype(float); z = lin(x, y); b = np.isnan(z); z[b] = near(x[b], y[b]); return z
print(f"높이장: 교내 중심선 점 {len(CP)}, z {CP[:, 2].min():.1f}..{CP[:, 2].max():.1f}")
# 1b) 지면 DEM (교내 점군): 1 m 칸 최저점 → 3×3 중앙값(잡음) → 21 m 열림(건물·나무 제거, 경사는 그대로) → 빈 칸 최근접 채움 → 가우시안
#     중심선만으로 만든 높이장은 차선 사이 먼 곳을 삼각형으로 이어 없는 경사(도로 104 130% 등)·타일 쐐기가 생겼음 (2026-11-27)
from scipy import ndimage
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import cKDTree
_raw = open(a.pcd, "rb").read(); _i = _raw.index(b"DATA binary\n") + 12
PCa = np.frombuffer(_raw[_i:], dtype=np.float32).reshape(-1, 4)[:, :3].astype(float); del _raw
gx0, gy0 = PCa[:, 0].min(), PCa[:, 1].min(); nxg = int((PCa[:, 0].max() - gx0) // 1) + 1; nyg = int((PCa[:, 1].max() - gy0) // 1) + 1
D = np.full((nxg, nyg), np.inf)
ix_, iy_ = ((PCa[:, 0] - gx0) // 1).astype(int), ((PCa[:, 1] - gy0) // 1).astype(int); np.minimum.at(D, (ix_, iy_), PCa[:, 2])
hole = ~np.isfinite(D); Dobs, (ii, jj) = ndimage.distance_transform_edt(hole, return_indices=True); D = D[ii, jj]
# 점군이 없는 칸(bag 이 안 지나간 도로 옆 등)은 최근접 채움 값이 수십 m 떨어진 비탈 높이라 도로 옆에 5–12 m 벽(협곡)이 생겼음 (2026-12-02)
# → 관측 칸까지 거리 Dobs 로 신뢰도: 3 m 안 1, 10 m 밖 0 → 그만큼 도로 높이장(hz)을 따름
D = ndimage.median_filter(D, 3); Op = ndimage.grey_opening(D, size=(21, 21)); D = np.where(D - Op < 0.3, D, Op)
D = ndimage.gaussian_filter(D, 3.0)
_dem_r = RegularGridInterpolator((gx0 + 0.5 + np.arange(nxg), gy0 + 0.5 + np.arange(nyg)), D, bounds_error=False, fill_value=None)
_conf_r = RegularGridInterpolator((gx0 + 0.5 + np.arange(nxg), gy0 + 0.5 + np.arange(nyg)), np.clip(1 - (Dobs - 3.0) / 7.0, 0, 1), bounds_error=False, fill_value=0.0)
def dem_i(P):                                                # 점군 범위 밖은 가장자리 값 (선형 외삽 금지)
    P = np.array(P, float); P[:, 0] = np.clip(P[:, 0], gx0 + 0.5, gx0 + nxg - 0.5); P[:, 1] = np.clip(P[:, 1], gy0 + 0.5, gy0 + nyg - 0.5); return _dem_r(P)
CPt = cKDTree(CP[:, :2])
def hs(x, y):
    """지면: 차선 3 m 안은 차선 높이 −0.15, 8 m 밖은 점군 DEM, 사이는 섞음. 점군 관측이 먼 곳은 DEM 대신 도로 높이장 (신뢰도 _conf_r)"""
    x, y = np.atleast_1d(x).astype(float), np.atleast_1d(y).astype(float)
    d, _ = CPt.query(np.c_[x, y]); w = np.clip((d - 3.0) / 5.0, 0, 1) * _conf_r(np.c_[x, y])
    zr = hz(x, y) - 0.15; zd = dem_i(np.c_[x, y])
    return (1 - w) * zr + w * zd
print(f"지면 DEM {nxg}×{nyg} (1 m), 빈 칸 {hole.mean() * 100:.0f}%")
# 주차장 평면 범위(층별 parking_lot 다각형) 합집합
lots = {}
for ls in lm.polygonLayer:
    if "type" in ls.attributes and ls.attributes["type"] == "parking_lot":
        f = ls.attributes["floor"] if "floor" in ls.attributes else "B3"; lots.setdefault(f, []).append(Polygon([(p.x, p.y) for p in ls]))
for ls in lm.lineStringLayer:
    if "type" in ls.attributes and ls.attributes["type"] == "parking_lot" and len(ls) > 2:
        f = ls.attributes["floor"] if "floor" in ls.attributes else "B3"; lots.setdefault(f, []).append(Polygon([(p.x, p.y) for p in ls]))
garage_fp = unary_union([p.buffer(0) for v in lots.values() for p in v]).buffer(2.0)
print("주차장 범위:", {k: round(sum(p.area for p in v)) for k, v in lots.items()}, "m²")
# 2) 교내 xodr 높이
X = ET.parse(a.flat + "/carla_map.xodr"); XR = X.getroot(); xodr_flat = open(a.flat + "/carla_map.xodr").read()
cm = carla.Map("k", xodr_flat); samp = {}
for w in cm.generate_waypoints(1.0):
    t = w.transform.location; samp.setdefault(w.road_id, []).append((w.s, t.x, -t.y))
def hermite(sk, zk):
    m = np.gradient(zk, sk) if len(sk) > 2 else np.full(len(sk), (zk[-1] - zk[0]) / max(sk[-1] - sk[0], 1e-6)); E = []
    for i in range(len(sk) - 1):
        h = sk[i + 1] - sk[i]; z0, z1, m0, m1 = zk[i], zk[i + 1], m[i], m[i + 1]
        E.append((sk[i], z0, m0, (3 * (z1 - z0) / h - 2 * m0 - m1) / h, (m0 + m1 - 2 * (z1 - z0) / h) / h ** 2))
    return E
nr = 0
for rd in XR.findall("road"):
    rid = int(rd.get("id")); L = float(rd.get("length")); S = samp.get(rid)
    if S:
        S = np.array(sorted(S)); sk = np.unique(np.r_[np.arange(0, L, 5.0), L])
        xs, ys = np.interp(sk, S[:, 0], S[:, 1]), np.interp(sk, S[:, 0], S[:, 2]); dd, _ = CPt.query(np.c_[xs, ys]); zk = np.where(dd < 4.0, hz(xs, ys), dem_i(np.c_[xs, ys]) + 0.05)   # 차선 없는 xodr 도로는 점군 지면
    else:
        g = rd.find("planView").findall("geometry"); x0, y0 = float(g[0].get("x")), float(g[0].get("y")); sk = np.array([0.0, L]); zk = np.repeat(hz(x0, y0), 2)
    ep = rd.find("elevationProfile")
    if ep is None: ep = ET.Element("elevationProfile"); rd.insert(list(rd).index(rd.find("planView")) + 1, ep)
    for e in list(ep): ep.remove(e)
    for s0, a0, b0, c0, d0 in hermite(sk, zk): ET.SubElement(ep, "elevation", s="%.4f" % s0, a="%.4f" % a0, b="%.6f" % b0, c="%.8f" % c0, d="%.10f" % d0)
    nr += 1
print(f"교내 도로 {nr} 개 높이 넣음")
# 3) 주차장 도로 (층마다)
rid0 = max(int(r.get("id")) for r in XR.findall("road")) + 1000; k = [0]
def add_road(name, C, w):
    d = np.diff(C[:, :2], axis=0); seg = np.linalg.norm(d, axis=1); keep = seg > 1e-3; C = np.vstack([C[0], C[1:][keep]]); d = np.diff(C[:, :2], axis=0); seg = np.linalg.norm(d, axis=1)
    if len(seg) == 0: return
    k[0] += 1; rd = ET.SubElement(XR, "road", name=f"garage_{name}", length="%.4f" % seg.sum(), id=str(rid0 + k[0]), junction="-1")
    ET.SubElement(rd, "link"); pv = ET.SubElement(rd, "planView"); ep = ET.SubElement(rd, "elevationProfile"); s = 0.0
    for i, (p, dd, l) in enumerate(zip(C[:-1], d, seg)):
        g = ET.SubElement(pv, "geometry", s="%.4f" % s, x="%.4f" % p[0], y="%.4f" % p[1], hdg="%.6f" % math.atan2(dd[1], dd[0]), length="%.4f" % l); ET.SubElement(g, "line")
        ET.SubElement(ep, "elevation", s="%.4f" % s, a="%.4f" % C[i, 2], b="%.6f" % ((C[i + 1, 2] - C[i, 2]) / l), c="0", d="0"); s += l
    ET.SubElement(rd, "lateralProfile"); ln = ET.SubElement(rd, "lanes"); ET.SubElement(ln, "laneOffset", s="0", a="%.4f" % (w / 2), b="0", c="0", d="0")
    sec = ET.SubElement(ln, "laneSection", s="0"); ce = ET.SubElement(sec, "center"); l0 = ET.SubElement(ce, "lane", id="0", type="none", level="false"); ET.SubElement(l0, "link")
    rt = ET.SubElement(sec, "right"); l1 = ET.SubElement(rt, "lane", id="-1", type="driving", level="false"); ET.SubElement(l1, "link")
    ET.SubElement(l1, "width", sOffset="0", a="%.4f" % w, b="0", c="0", d="0")
fz = {}; ng = 0
for l in lm.laneletLayer:
    n = nm(l)
    if not isg(n) or "_out_" in n: continue
    C = cl(l); w = float(np.median([math.hypot(p.x - q.x, p.y - q.y) for p, q in zip(l.leftBound, l.rightBound)][:3] or [3.0])) if len(l.leftBound) == len(l.rightBound) else 3.0
    add_road(n, C, w); ng += 1
    if "_aisle" in n: fz.setdefault(n[:2], []).append(np.median(C[:, 2]))
fz = {f: float(np.median(v)) for f, v in fz.items()}; print("층 바닥 높이:", {f: round(v, 2) for f, v in sorted(fz.items())})
lines = []; nst = 0
for ls in lm.lineStringLayer:
    if "type" not in ls.attributes or ls.attributes["type"] != "parking_space": continue
    P = np.array([[p.x, p.y, p.z] for p in ls]); w = float(ls.attributes["width"]) if "width" in ls.attributes else 2.5
    a_, b_ = P[0], P[-1]; d = (b_ - a_)[:2]; Lg = np.linalg.norm(d)
    if Lg < 1: continue
    z = float(np.mean(P[:, 2])); add_road("stall", np.array([[*a_[:2], z + 0.001], [*b_[:2], z + 0.001]]), w); nst += 1
    u = d / Lg; r = np.array([-u[1], u[0]]) * w / 2
    for o_ in (r, -r): lines.append([*(a_[:2] + o_), *(b_[:2] + o_), z + 0.03])
    lines.append([*(b_[:2] + r), *(b_[:2] - r), z + 0.03])
print(f"주차장 도로: lanelet {ng}, 주차면 {nst}, 주차선 {len(lines)}")
ET.indent(XR, "  "); X.write(O + "carla_map.xodr", encoding="utf-8", xml_declaration=True)
# 4) 소품: 건물·땅·펜스·기둥
pj = json.load(open(a.flat + "/carla_props.json"))
byb = {}
for c in pj["cubes"]: byb.setdefault(c[5] if len(c) > 5 else -1, []).append(c)
for bi, cs in byb.items():
    dz = float(np.min(hz([c[0] for c in cs], [-c[1] for c in cs])))
    for c in cs: c[2] = round(c[2] + dz, 3)
pj["props"] = [[m_, x, y, round(z + float(hs(x, -y)[0]) + 0.15, 3), yw, sc] for m_, x, y, z, yw, sc in pj.get("props", [])]
# 땅 타일: 기존 바닥판 덮던 범위
T = a.tile; tiles = []; skipped = 0
GSa = np.vstack([cl(l, 0.5) for l in lm.laneletLayer if isg(nm(l)) and "_out_" not in nm(l)]); GT = cKDTree(GSa[:, :2])
ntrench = [0]
def emit(mx, my, sz):
    """sz 칸에 평면 맞춤: 잔차 0.15 m 넘으면 4 칸으로 나눔(최소 2 m). 윗면은 지면보다 항상 아래(도로를 뚫고 올라오지 않게), 35° 넘으면 기울이지 않음"""
    dr, _ = CPt.query([mx, my]); near = dr < sz / 2 + 5
    u = np.linspace(-sz * 0.6, sz * 0.6, 7); UX, UY = np.meshgrid(u, u); px, py = mx + UX.ravel(), my + UY.ravel(); z = hs(px, py)   # 평면이 8%+ 커지니 칸보다 넓게 표본
    A = np.c_[UX.ravel(), UY.ravel(), np.ones(49)]; (gx, gy, c), *_ = np.linalg.lstsq(A, z, rcond=None); r = z - A @ [gx, gy, c]
    # 주차장 경사로·진입 통로(B*_ lanelet)가 땅 밑으로 지나가면 그 위는 비움 (안 그러면 교내 지면이 입구를 덮음)
    gi = GT.query_ball_point([mx, my], sz * 0.75 + 2.5)
    if gi and (GSa[gi, 2] < c + 0.4 * 0 + float(r.max()) - 0.3).any():
        if sz > 2.01:
            for dx in (-sz / 4, sz / 4):
                for dy in (-sz / 4, sz / 4): emit(mx + dx, my + dy, sz / 2)
        else: ntrench[0] += 1
        return
    if np.abs(r).max() > (a.res_near if near else a.res_far) and sz > a.min_tile + 0.01:
        for dx in (-sz / 4, sz / 4):
            for dy in (-sz / 4, sz / 4): emit(mx + dx, my + dy, sz / 2)
        return
    # 두께 없는 평면(/Engine/BasicShapes/Plane)이라 기울여도 옆면이 튀어나오지 않음 → 평면 맞춤 그대로, 도로 4 m 안만 지면 아래로 내림
    top = c + (float(r.min()) - 0.05 if near else -0.03)
    tiles.append([round(mx, 2), round(-my, 2), round(top, 3), round(gx, 4), round(gy, 4), sz])
G = pj.get("ground", [])                                   # 바닥판 정사각형들 합집합을 한 격자로 (판마다 따로 깔면 경계에 틈)
x0_, x1_ = min(g[0] - g[3] / 2 for g in G), max(g[0] + g[3] / 2 for g in G); y0_, y1_ = min(g[1] - g[3] / 2 for g in G), max(g[1] + g[3] / 2 for g in G)
inside = lambda tx, ty: any(abs(tx - g[0]) <= g[3] / 2 and abs(ty - g[1]) <= g[3] / 2 for g in G)
for tx in np.arange(x0_ + T / 2, x1_, T):
    for ty in np.arange(y0_ + T / 2, y1_, T):
        if not inside(tx, ty): continue
        if True:
            mx, my = tx, -ty
            if garage_fp.contains(Point(mx, my)): skipped += 1; continue
            emit(mx, my, T)
# 기울기 → CARLA 회전 (pitch, roll): 윗면 법선이 지도 (−gx, −gy, 1) (CARLA (−gx, +gy, 1)) 이 되도록, 부호는 carla.Transform 으로 확인
def rot_for(gx, gy):
    n = np.array([-gx, gy, 1.0]); n /= np.linalg.norm(n); best = None
    for sp in (1, -1):
        for sr in (1, -1):
            r = carla.Rotation(pitch=sp * math.degrees(math.atan(gx)), yaw=0.0, roll=sr * math.degrees(math.atan(gy)))
            u = carla.Transform(carla.Location(), r).get_up_vector(); e = np.linalg.norm(np.array([u.x, u.y, u.z]) - n)
            if best is None or e < best[0]: best = (e, sp, sr)
    return best[1], best[2]
SP, SR = rot_for(0.2, 0.1); print("타일 기울기 부호 pitch, roll:", SP, SR)
pj["ground"] = []
pj["terrain"] = [[tx, ty, h0, SP * math.degrees(math.atan(gx)), SR * math.degrees(math.atan(gy)), sz, "plane", "ground"] for tx, ty, h0, gx, gy, sz in tiles]   # 8번째 = 태그 (decorate_carla_3d.py 가 ground/surface 만 색칠)
from collections import Counter
print(f"땅 타일 {len(tiles)} 개 {dict(Counter(t[5] for t in tiles))}, 주차장 위 비움 {skipped}, 경사로 위 비움 {ntrench[0]}")
# 주차장 슬래브: 바닥·층 사이 천장·지붕 (지붕 윗면 = 교내 점군 지상면 → B1 위 운동장·농구장)
from scipy.spatial import cKDTree
PC = PCa
fl = sorted(fz, key=lambda f: -fz[f])                                   # 위층부터 (B1, B2, B3)
fpF = {f: unary_union([p.buffer(0) for p in lots.get(f, [])]) for f in fl}
bx = garage_fp.bounds; k_ = (PC[:, 0] > bx[0]) & (PC[:, 0] < bx[2]) & (PC[:, 1] > bx[1]) & (PC[:, 1] < bx[3]) & (PC[:, 2] > fz[fl[0]] + 2.8); PCg = PC[k_]
C_ = a.cell; gidx = {}
for (x, y, z) in PCg: gidx.setdefault((int(math.floor(x / C_)), int(math.floor(y / C_))), []).append(z)
def surf(x, y):                                                        # 지상면: 칸 점 높이 낮은 10% (울타리·나무 제외), 없으면 높이장
    v = gidx.get((int(math.floor(x / C_)), int(math.floor(y / C_))))
    return float(np.percentile(v, 10)) if v and len(v) >= 5 else float(hz(x, y)[0])
# 차량 통로 표본 (모든 lanelet 중심선, 폭 반 + 여유): 슬래브가 차 높이(바닥 +0.05 ~ +2.2 m)와 겹치면 그 칸은 뚫음
VS = np.vstack([cl(l, 0.5) for l in lm.laneletLayer if "_out_" not in nm(l)]); VT = cKDTree(VS[:, :2])
def blocked(x, y, half, zb, zt, r=None):
    """슬래브 [zb, zt] 와 차 높이(lanelet + 0.05 ~ +2.2 m)가 겹치면 겹치는 lanelet 중 가장 높은 차 지붕 높이, 아니면 None"""
    top = None
    for j in VT.query_ball_point([x, y], half + 1.9 if r is None else r):
        zl = VS[j, 2]
        if zl + 0.05 < zt and zl + 2.2 > zb: top = max(top or -1e9, zl + 2.35)
    return top
slabs = []; nhole = 0
SL = a.slab
# 층 높이(바닥~천장 아랫면): 위층 있으면 위층 바닥 − 슬래브 두께, 맨 위층은 roof_clear (지상면이 더 낮으면 지상면 − 0.3)
clr = {}
for i_, f in enumerate(fl): clr[f] = (fz[fl[i_ - 1]] - SL - fz[f]) if i_ > 0 else a.roof_clear
print("층 높이(바닥→천장):", {f: round(v, 2) for f, v in clr.items()}, f"슬래브 {SL} m")
def fill(poly, zb_of, zt_of, kind):
    """poly 안 C_ 칸마다 슬래브 [zb, zt]: 두께 없는 평면 두 장(윗면 위로, 아랫면 아래로 뒤집어) — 얇은 슬래브를 정육면체로 메우면 수만 개라
    바닥은 윗면만. 경사로가 지나가면 천장·지붕은 아랫면을 차 지붕 위로 올리고, 안 되면 뚫음"""
    global nhole
    if poly.is_empty: return
    b = poly.bounds
    for cx in np.arange(math.floor(b[0] / C_) * C_ + C_ / 2, b[2], C_):
        for cy in np.arange(math.floor(b[1] / C_) * C_ + C_ / 2, b[3], C_):
            if not poly.contains(Point(cx, cy)): continue
            zb, zt = zb_of(cx, cy), zt_of(cx, cy)
            if zt - zb < 0.1: continue
            hit = blocked(cx, cy, C_ / 2, zb, zt)
            if hit is not None:
                if kind.endswith("바닥") or zt - hit < 0.1: nhole += 1; continue
                zb = hit
            slabs.append([round(cx, 3), round(-cy, 3), round(zt, 3), 0.0, 0.0, C_, "plane", "surface" if kind.endswith("지붕") else "garage"])   # 지붕 윗면 = 지상(운동장·농구장)
            if not kind.endswith("바닥"): slabs.append([round(cx, 3), round(-cy, 3), round(zb, 3), 0.0, 180.0, C_, "plane", "garage"])
for i_, f in enumerate(fl):
    P_ = fpF[f]; up = fl[i_ - 1] if i_ > 0 else None; lo = fl[i_ + 1] if i_ + 1 < len(fl) else None
    under_up = P_.intersection(fpF[up]) if up else P_.intersection(P_.buffer(-1e6))
    roof = P_.difference(fpF[up]) if up else P_
    if up: fill(under_up, lambda x, y, f=f: fz[f] + clr[f], lambda x, y, up=up: fz[up] - 0.03, f"{f} 천장")
    fill(roof, lambda x, y, f=f: min(fz[f] + clr[f], surf(x, y) - 0.35), lambda x, y: surf(x, y) - 0.05, f"{f} 지붕")
    floor_only = P_.difference(fpF[lo]) if lo else P_
    fill(floor_only, lambda x, y, f=f: fz[f] - 1.0, lambda x, y, f=f: fz[f] - 0.03, f"{f} 바닥")
# 층 바깥 벽: 각 층 평면 경계를 따라 바닥 ~ 천장 높이 정육면체(바깥으로 반 칸), 경사로·도로가 경계를 넘는 곳은 비움
nwall = 0
for f in fl:
    W_ = clr[f]
    for g in getattr(fpF[f], "geoms", [fpF[f]]):
        ring = g.exterior; L = ring.length; inner = g.buffer(-0.1)
        for d in np.arange(0, L, W_):
            p0 = ring.interpolate(d); p1 = ring.interpolate(min(d + 0.1, L)); tx, ty = p1.x - p0.x, p1.y - p0.y; n = math.hypot(tx, ty) or 1
            nx, ny = ty / n, -tx / n
            if inner.contains(Point(p0.x + nx, p0.y + ny)): nx, ny = -nx, -ny      # 바깥쪽 법선
            cx, cy = p0.x + nx * W_ / 2, p0.y + ny * W_ / 2
            if any(q.contains(Point(cx, cy)) for q in fpF.values()): continue        # 다른 층과 이어지는 곳
            if blocked(cx, cy, 0, fz[f], fz[f] + W_, r=1.6) is not None: continue
            slabs.append([round(cx, 3), round(-cy, 3), round(fz[f] + W_, 3), 0.0, 0.0, round(W_, 3)]); nwall += 1
print(f"층 바깥 벽 정육면체 {nwall}")
pj["terrain"] += slabs
print(f"주차장 슬래브 평면·벽 {len(slabs)} (경사로·도로 구멍 칸 {nhole}), 지붕 지상면 점 {len(PCg)}")
# 운동장 펜스 등 주차장 위 소품은 지상면(점군) 높이로
for pr in pj["props"]:
    x, y = pr[1], -pr[2]
    if garage_fp.contains(Point(x, y)): pr[3] = round(pr[3] - float(hz(x, y)[0]) + surf(x, y), 3)
# 주차장 기둥·벽 (층 바닥 높이)
ob = json.load(open(a.obst)); garage = []; Hc = 2.4
def column(x, y, s, yaw, z0):
    for j in range(max(1, int(math.ceil(Hc / s)))): garage.append([round(x, 3), round(-y, 3), round(z0 + s / 2 + j * s, 3), round(-math.degrees(yaw), 2), round(s, 3)])
for F, d in ob.items():
    z0 = fz.get(F, 0.0)
    for x, y, s in d["pillars"]: column(x, y, s, 0.0, z0)
    for cx, cy, Lw, Ww, yaw in d["walls"]:
        s = float(np.clip(Ww, 0.3, 0.6)); u = np.array([math.cos(yaw), math.sin(yaw)])
        for t in np.arange(-Lw / 2 + s / 2, Lw / 2 - s / 2 + 1e-6, s): column(cx + t * u[0], cy + t * u[1], s, yaw, z0)
pj["garage"] = garage; pj["lines"] = [[round(l[0], 3), round(-l[1], 3), round(l[2], 3), round(-l[3], 3), round(l[4], 3)] for l in lines]
json.dump(pj, open(O + "carla_props.json", "w"))
print(f"기둥·벽 정육면체 {len(garage)}, 건물 {len(byb)}, 소품 {len(pj['props'])}")
for f in ("lanelet2_map.osm", "map_projector_info.yaml"): shutil.copy(a.ll + "/" + f, O + f)
if os.path.isdir(a.ll + "/layers"): shutil.copytree(a.ll + "/layers", O + "layers", dirs_exist_ok=True)
# 검증: xodr 다시 읽어 waypoint z 와 lanelet z 비교
m2 = carla.Map("k3", open(O + "carla_map.xodr").read()); wp = m2.generate_waypoints(2.0)
gz = np.array([w.transform.location.z for w in wp if not w.is_junction]); gx = np.array([w.transform.location.x for w in wp if not w.is_junction]); gy = -np.array([w.transform.location.y for w in wp if not w.is_junction])
ok = np.array([not garage_fp.contains(Point(x, y)) for x, y in zip(gx, gy)])
err = gz[ok] - hz(gx[ok], gy[ok]); print(f"검증: waypoint {len(wp)}, 교내 z 오차 중앙값 {np.median(np.abs(err)):.3f} m, 95% {np.percentile(np.abs(err), 95):.3f} m, z {gz.min():.1f}..{gz.max():.1f}")
print("saved", O)
