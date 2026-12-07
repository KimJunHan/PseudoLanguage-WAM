"""지하주차장 전용 레이어: 주차 차량 윤곽, 주차면(빈/점유), 기둥, 벽.
주차선 도색이 LiDAR 반사 강도로 거의 보이지 않고, 나란히 선 차량은 누적 점군에서 서로 붙어 한 대씩 분리되지 않는다.
그래서 주차면은 통로(drivable) 가장자리를 따라가며 바깥쪽 0.5–4.5 m 에 차가 들어갈 바닥(지면 또는 차체)이 있는 구간을 찾고
그 구간을 stall_w 간격으로 나눠 stall_w × stall_l 칸을 배치한다. 칸 안 차체 높이(바닥 위 0.5–1.5 m) 점유율로 점유/빈 칸을 정한다.
  sonata/slam/.venv/bin/python parking_layers.py level.las level_floor.npz drivable.gpkg OUT.gpkg [--cell 0.1 --stall_w 2.5 --stall_l 5.0]
입력 level.las 는 level_filter.py 출력(바닥 기준 재분류: 1 지면, 3 저물체, 4 물체 0.5–2.3 m)."""
import argparse, json, numpy as np, laspy, cv2, geopandas as gpd
from scipy import ndimage as ndi
from shapely.geometry import Polygon, Point
from shapely.ops import unary_union
from shapely import affinity
ap = argparse.ArgumentParser(); ap.add_argument("las"); ap.add_argument("floor"); ap.add_argument("drivable"); ap.add_argument("out")
ap.add_argument("--cell", type=float, default=0.10); ap.add_argument("--stall_w", type=float, default=2.5); ap.add_argument("--stall_l", type=float, default=5.0); ap.add_argument("--min_edge", type=float, default=5.0, help="이보다 짧은 통로 변(섬 끝 등)에는 주차면을 두지 않음"); ap.add_argument("--simplify", type=float, default=1.5, help="통로 경계 단순화 허용오차(m): 차량 앞면으로 울퉁불퉁한 경계를 직선 변으로")
a = ap.parse_args(); XO, YO = 199000.0, 556000.0
las = laspy.read(a.las); x, y, c = np.asarray(las.x), np.asarray(las.y), np.asarray(las.classification)
x0, y0 = x.min() - 1, y.min() - 1; W, H = int((x.max() - x0) / a.cell) + 2, int((y.max() - y0) / a.cell) + 2
ix = ((x - x0) / a.cell).astype(np.int32); iy = ((y - y0) / a.cell).astype(np.int32)
def acc(m):
    o = np.zeros((H, W), np.int32); np.add.at(o, (iy[m], ix[m]), 1); return o
cg, co = acc((c == 1) | (c == 2)), acc(c == 4)
F = np.load(a.floor); fl = F["floor"]; fi = np.clip(((x - float(F["x0"])) / float(F["cell"])).astype(int), 0, fl.shape[1] - 1); fj = np.clip(((y - float(F["y0"])) / float(F["cell"])).astype(int), 0, fl.shape[0] - 1)
hh = np.asarray(las.z) - fl[fj, fi]; cb = acc((c == 4) & (hh > 0.5) & (hh < 1.5))      # 차체 높이 대역
to_xy = lambda r, cc: (x0 + (cc + 0.5) * a.cell, y0 + (r + 0.5) * a.cell)
drv = gpd.read_file(a.drivable, layer="drivable"); crs = drv.crs
dm = np.zeros((H, W), np.uint8)
for g in drv.geometry:
    for p in (g.geoms if g.geom_type == "MultiPolygon" else [g]):
        pts = ((np.asarray(p.exterior.coords) - [x0, y0]) / a.cell).astype(np.int32); cv2.fillPoly(dm, [pts], 1)
        for h in p.interiors: cv2.fillPoly(dm, [((np.asarray(h.coords) - [x0, y0]) / a.cell).astype(np.int32)], 0)
obj = (co >= 3) & (dm == 0)
obj = ndi.binary_opening(obj, np.ones((2, 2), bool))
lab, n = ndi.label(obj, np.ones((3, 3), bool))
cars, pillars, walls = [], [], []
for i, sl in enumerate(ndi.find_objects(lab), 1):
    m = lab[sl] == i; area = m.sum() * a.cell ** 2
    if area < 0.15: continue
    rr, cc = np.nonzero(m); pts = np.c_[cc + sl[1].start, rr + sl[0].start].astype(np.float32)
    (cx, cy), (w_, h_), ang = cv2.minAreaRect(pts); L, Wd = max(w_, h_) * a.cell, min(w_, h_) * a.cell
    if L < Wd + 1e-6: continue
    yaw = np.deg2rad(ang if w_ >= h_ else ang + 90.0)                           # 장축 방향(셀 좌표, y 위)
    X, Y = to_xy(cy, cx); fill = area / max(L * Wd, 1e-6)
    rec = dict(x=X, y=Y, L=L, W=Wd, yaw=yaw, area=area, fill=fill)
    if 3.4 <= L <= 6.0 and 1.4 <= Wd <= 2.4 and fill > 0.45: cars.append(rec)
    elif 3.4 <= L <= 6.0 and 2.4 < Wd <= 2.7 * 4 and fill > 0.45:             # 나란히 붙은 차량 n 대: 단축 방향으로 나눔
        k = int(round(Wd / 2.5)); u = np.array([-np.sin(yaw), np.cos(yaw)])
        for j in range(k):
            off = (j - (k - 1) / 2) * Wd / k; cars.append(dict(rec, x=X + off * u[0], y=Y + off * u[1], W=Wd / k, split=k))
    elif L <= 1.5 and Wd >= 0.3 and area <= 2.0: pillars.append(rec)
    elif Wd <= 0.8 and L >= 2.0: walls.append(rec)
def rect(r, L, Wd):
    p = Polygon([(-L / 2, -Wd / 2), (L / 2, -Wd / 2), (L / 2, Wd / 2), (-L / 2, Wd / 2)])
    return affinity.translate(affinity.rotate(p, r["yaw"], use_radians=True), r["x"], r["y"])
print(f"차량 {len(cars)}  기둥 {len(pillars)}  벽 {len(walls)}")
# 주차면: 통로 가장자리 스윕
car = cb >= 2; floor_ok = (cg >= 1) | (co >= 1)                        # 차 밑 지면은 안 보이므로 '관측된 셀' 이면 공간 있음
def frac(mask, X, Y):
    r = ((Y - y0) / a.cell).astype(int); cc = ((X - x0) / a.cell).astype(int); ok = (r >= 0) & (r < H) & (cc >= 0) & (cc < W)
    v = np.zeros(X.shape, bool); v[ok] = mask[r[ok], cc[ok]]; return v
drv_union = unary_union(list(drv.geometry)).buffer(0)
rings = []
for p in (drv_union.geoms if drv_union.geom_type == "MultiPolygon" else [drv_union]):
    rings += [p.exterior] + list(p.interiors)
stalls, depths = [], np.arange(0.5, 4.51, 0.25)
for ring in rings:
    pts = np.asarray(ring.simplify(a.simplify).coords)
    for q in range(len(pts) - 1):
        A_, B_ = pts[q], pts[q + 1]; Ls = np.linalg.norm(B_ - A_)
        if Ls < a.min_edge: continue
        t = (B_ - A_) / Ls; n_ = np.array([-t[1], t[0]])
        mid = (A_ + B_) / 2
        if drv_union.contains(Point(*(mid + 1.0 * n_))): n_ = -n_                     # 통로 바깥쪽
        ss = np.arange(0.3, Ls - 0.3, 0.1)
        if len(ss) == 0: continue
        Xs = A_[0] + np.outer(ss, np.ones_like(depths)) * t[0] + np.outer(np.ones_like(ss), depths) * n_[0]
        Ys = A_[1] + np.outer(ss, np.ones_like(depths)) * t[1] + np.outer(np.ones_like(ss), depths) * n_[1]
        fo = frac(floor_ok, Xs, Ys).mean(1); co_ = frac(car, Xs, Ys).mean(1)
        good = fo > 0.5
        # 연속 구간 → stall_w 단위 칸
        run, st_ = [], None
        for k_, g_ in enumerate(np.r_[good, False]):
            if g_ and st_ is None: st_ = k_
            if not g_ and st_ is not None: run.append((st_, k_)); st_ = None
        for s0, s1 in run:
            Lr = (s1 - s0) * 0.1; m = int(Lr // a.stall_w)
            if m < 1: continue
            off = ss[s0] + (Lr - m * a.stall_w) / 2
            for j in range(m):
                sc = off + (j + 0.5) * a.stall_w; k0, k1 = int((sc - a.stall_w / 2 - 0.3) / 0.1), int((sc + a.stall_w / 2 - 0.3) / 0.1)
                cen = A_ + t * sc + n_ * (0.25 + a.stall_l / 2)
                stalls.append(dict(x=cen[0], y=cen[1], yaw=float(np.arctan2(n_[1], n_[0])), occ=int(co_[max(k0, 0):k1].mean() > 0.25), row=q, seg_len=Ls))
# 겹치는 칸·통로 침범 칸 제거: 긴 변에서 나온 칸 우선, 이미 받은 칸과 25% 이상 겹치거나 통로와 15% 이상 겹치면 버림
from shapely.strtree import STRtree
keep, acc_geoms = [], []
for st in sorted(stalls, key=lambda r: -r["seg_len"]):
    g = rect(st, a.stall_l, a.stall_w)
    if g.intersection(drv_union).area > 0.15 * g.area: continue
    if any(g.intersection(h).area > 0.25 * g.area for h in acc_geoms if h.distance(g) < 0.01): continue
    keep.append(st); acc_geoms.append(g)
stalls = keep; added = sum(1 for s_ in stalls if not s_["occ"])
print(f"주차면 {len(stalls)} (점유 {len(stalls) - added}, 빈 칸 {added})")
G = lambda recs, L, Wd: [rect(r, L if L else r["L"], Wd if Wd else r["W"]) for r in recs]
gdfs = {
    "parked_vehicle": gpd.GeoDataFrame(dict(length=[r["L"] for r in cars], width=[r["W"] for r in cars]), geometry=G(cars, None, None), crs=crs),
    "parking_stall": gpd.GeoDataFrame(dict(occupied=[r["occ"] for r in stalls], edge=[r.get("row", -1) for r in stalls]), geometry=G(stalls, a.stall_l, a.stall_w), crs=crs),
    "pillar": gpd.GeoDataFrame(dict(area=[r["area"] for r in pillars]), geometry=G(pillars, None, None), crs=crs),
    "wall": gpd.GeoDataFrame(dict(length=[r["L"] for r in walls]), geometry=G(walls, None, None), crs=crs),
}
zone = unary_union([g.buffer(0.3) for g in gdfs["parking_stall"].geometry]).buffer(-0.3) if stalls else None
if zone is not None: gdfs["parking_zone"] = gpd.GeoDataFrame(geometry=[zone], crs=crs).explode(index_parts=False)
for k, g in gdfs.items(): g.to_file(a.out, layer=k, driver="GPKG")
json.dump(dict(stalls=len(stalls), occupied=len(stalls) - added, empty=added, pillars=len(pillars), walls=len(walls), isolated_vehicles=len(cars)), open(a.out.replace(".gpkg", "_stats.json"), "w"), indent=1)
print("saved", a.out, {k: len(v) for k, v in gdfs.items()})
