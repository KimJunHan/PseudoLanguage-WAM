"""5단계 BEV 래스터 → 벡터.  라벨 LAS 의 marking(2) 점을 cell(기본 0.10 m) 격자에 래스터화 → 모폴로지 정리 → skeletonize
→ 픽셀 그래프 추적으로 polyline → Douglas-Peucker 단순화 → 길이·방향으로 lane_divider / stop_line / crosswalk 분류 → GPKG(EPSG:5186).
road_boundary 는 ground(1)/low(3) 경계: ground 마스크 외곽선 중 low 점에 인접한 부분.
  sonata/slam/.venv/bin/python vectorize.py labeled.las out.gpkg [--cell 0.10] [--min_len 1.0] [--tol 0.08]
(검수 전 1차 자동 결과. QGIS 에서 정사영상·GeoTIFF 와 겹쳐 확인·편집 → s7 lanelet 생성)"""
import sys, argparse, json, numpy as np, laspy, cv2
from skimage.morphology import skeletonize, remove_small_objects
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union
import geopandas as gpd
ap = argparse.ArgumentParser(); ap.add_argument("las"); ap.add_argument("out"); ap.add_argument("--cell", type=float, default=0.10)
ap.add_argument("--min_len", type=float, default=1.0); ap.add_argument("--tol", type=float, default=0.08); ap.add_argument("--min_px", type=int, default=12); ap.add_argument("--mark_dI", type=float, default=18.0)
a = ap.parse_args()
las = laspy.read(a.las); x, y, c = np.asarray(las.x), np.asarray(las.y), np.asarray(las.classification)
x0, y0 = x.min() - 1, y.min() - 1; W, H = int((x.max() - x0) / a.cell) + 2, int((y.max() - y0) / a.cell) + 2
def raster(mask):
    img = np.zeros((H, W), np.uint8); ix = ((x[mask] - x0) / a.cell).astype(int); iy = ((y[mask] - y0) / a.cell).astype(int); img[iy, ix] = 1; return img
def to_xy(rc):  # (row, col) 픽셀 → 5186 좌표 (셀 중심)
    return np.c_[x0 + (rc[:, 1] + 0.5) * a.cell, y0 + (rc[:, 0] + 0.5) * a.cell]
def trace(skel):
    """skeleton 픽셀 그래프를 분기점에서 끊어 polyline 들로 추적."""
    H_, W_ = skel.shape; pts = np.argwhere(skel); idx = {tuple(p): i for i, p in enumerate(pts)}
    nb = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    deg = np.zeros(len(pts), int); adj = [[] for _ in pts]
    for i, (r, cc) in enumerate(pts):
        for dr, dc in nb:
            j = idx.get((r + dr, cc + dc))
            if j is not None: adj[i].append(j)
        deg[i] = len(adj[i])
    used = np.zeros(len(pts), bool); lines = []
    ends = [i for i in range(len(pts)) if deg[i] != 2]
    def walk(s, nxt):
        line = [s]; prev, cur = s, nxt
        while True:
            line.append(cur)
            if deg[cur] != 2: break
            n2 = [j for j in adj[cur] if j != prev]
            if not n2: break
            prev, cur = cur, n2[0]
            if cur == s: break
        return line
    visited_edges = set()
    for s in ends:
        for n in adj[s]:
            if (s, n) in visited_edges: continue
            line = walk(s, n)
            for u, v in zip(line[:-1], line[1:]): visited_edges.add((u, v)); visited_edges.add((v, u))
            if len(line) >= 2: lines.append(pts[line])
    # 남은 순수 고리(모두 deg 2)
    for i in range(len(pts)):
        if deg[i] == 2 and not any((i, j) in visited_edges for j in adj[i]):
            line = walk(i, adj[i][0])
            for u, v in zip(line[:-1], line[1:]): visited_edges.add((u, v)); visited_edges.add((v, u))
            if len(line) >= 2: lines.append(pts[line])
    return lines
# --- 노면표시: 지면(1)+marking(2) 점의 평균 intensity BEV → white top-hat(1 m) 으로 국소 배경 대비 밝은 화소 → 마스크
#   (스캔별 marking 라벨만 쓰면 연석·차량 하부 noise 와 겹쳐 대부분 지워지므로, 지도 전체 intensity 래스터에서 다시 뽑는다)
gm = (c == 1) | (c == 2); inten = np.asarray(las.intensity).astype(np.float32)
ix = ((x[gm] - x0) / a.cell).astype(int); iy = ((y[gm] - y0) / a.cell).astype(int)
ssum = np.zeros((H, W), np.float32); cnt = np.zeros((H, W), np.float32); np.add.at(ssum, (iy, ix), inten[gm]); np.add.at(cnt, (iy, ix), 1)
mean_i = np.where(cnt > 0, ssum / np.maximum(cnt, 1), 0).astype(np.float32)
filled = cv2.morphologyEx(mean_i, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))               # 빈 셀 메움
kk = int(round(1.0 / a.cell)) | 1; bg = cv2.morphologyEx(filled, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kk, kk)))
tophat = filled - bg
m = ((tophat > a.mark_dI) & (filled > 1.5 * np.maximum(bg, 1)) & (cnt > 0)).astype(np.uint8); k = np.ones((3, 3), np.uint8)
m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k); m = remove_small_objects(m.astype(bool), a.min_px).astype(np.uint8)
sk = skeletonize(m.astype(bool))
feats = []
for rc in trace(sk):
    ls = LineString(to_xy(rc)).simplify(a.tol)
    if ls.length < a.min_len: continue
    feats.append(ls)
# 분류: 길이·방향.  주행방향 = 근처 긴 선들의 주된 방향 (전체 선 길이 가중 방향 히스토그램, 10° bin)
def ang(ls):
    p = np.asarray(ls.coords); d = p[-1] - p[0]; return np.degrees(np.arctan2(d[1], d[0])) % 180
rows = []
if feats:
    A = np.array([ang(l) for l in feats]); L = np.array([l.length for l in feats])
    hist = np.zeros(18); 
    for aa, ll in zip(A, L): hist[int(aa // 10) % 18] += ll
    main = (hist.argmax() * 10 + 5)
    for ls, aa, ll in zip(feats, A, L):
        d = min(abs(aa - main), 180 - abs(aa - main))
        if ll >= 3.0 and d < 25: cls = "lane_divider"
        elif ll < 8.0 and d > 60: cls = "stop_line_or_crosswalk"
        else: cls = "marking_other"
        rows.append(dict(geometry=ls, cls=cls, length=float(ll), angle=float(aa)))
    # 횡단보도: 평행한 짧은 가로선 묶음(간격 < 1.2 m, 3개 이상) → 볼록껍질 폴리곤
    short = [r for r in rows if r["cls"] == "stop_line_or_crosswalk"]
    if len(short) >= 3:
        u = unary_union([r["geometry"].buffer(0.7) for r in short])
        polys = [u] if u.geom_type == "Polygon" else list(u.geoms)
        for pg in polys:
            inside = [r for r in short if r["geometry"].intersects(pg)]
            if len(inside) >= 3:
                for r in inside: r["cls"] = "crosswalk_stripe"
                rows.append(dict(geometry=pg.convex_hull, cls="crosswalk", length=float(pg.length), angle=0.0))
    for r in rows:
        if r["cls"] == "stop_line_or_crosswalk": r["cls"] = "stop_line"
# --- 도로 경계(연석): low(3) 점 래스터 → 닫기 → skeleton → polyline (나무 밑동 등 작은 덩어리는 크기·길이로 제거)
low = raster(c == 3); low = cv2.morphologyEx(low, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)); low = remove_small_objects(low.astype(bool), 40).astype(np.uint8)
for rc in trace(skeletonize(low.astype(bool))):
    ls = LineString(to_xy(rc)).simplify(a.tol)
    if ls.length >= 3.0: rows.append(dict(geometry=ls, cls="road_boundary", length=float(ls.length), angle=float(ang(ls))))
import os
if os.path.exists(a.out): os.remove(a.out)                      # 레이어 단위 저장이라 이전 파일의 다른 레이어가 남지 않게
gdf = gpd.GeoDataFrame(rows, crs="EPSG:5186") if rows else gpd.GeoDataFrame(columns=["geometry", "cls"], geometry="geometry", crs="EPSG:5186")
for cls in sorted(set(gdf["cls"])) if len(gdf) else []:
    gdf[gdf["cls"] == cls].to_file(a.out, layer=cls, driver="GPKG")
print(a.out, {cls: int((gdf["cls"] == cls).sum()) for cls in sorted(set(gdf["cls"]))} if len(gdf) else "empty")
