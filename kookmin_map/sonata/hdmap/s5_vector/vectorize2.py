"""5단계 v2: 주행가능영역(drivable) 기반 벡터화.
  지면 셀 중 비지면(low/object) 점이 지면 점의 ng_ratio 이상인 '장벽' 셀과 급경사(0.6 m 기선 기울기 ≥ grad_max) 셀을 뺀 뒤, 연결요소 중
  궤적이 지나는 것 = drivable (traj_r 이내).  연석(road_boundary) = drivable 외곽선(바깥쪽 높이 단차 → 'curb', 비지면 → 'obstacle', 데이터 없음 → 'edge'=지도 끝, 제외).
  노면표시 = drivable 내부의 class-2(스캔별 intensity 라벨) 셀 비율 ≥ mark_ratio (+ top-hat 보조) → skeleton → polyline; 궤적 방향 기준으로 lane_divider / stop_line / crosswalk / marking_other.
  sonata/slam/.venv/bin/python vectorize2.py labeled.las traj_5186.tum out.gpkg [--cell 0.10 --grad_max 0.35 --ng_ratio 0.5 --mark_ratio 0.3 --mark_dI 25 --traj_r 30]
레이어: drivable(polygon), road_boundary(kind), lane_divider, stop_line, crosswalk, crosswalk_stripe, marking_other (EPSG:5186)"""
import sys, os, argparse, numpy as np, laspy, cv2
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize, remove_small_objects, remove_small_holes
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union
import geopandas as gpd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from pixgraph import trace
ap = argparse.ArgumentParser(); ap.add_argument("las"); ap.add_argument("traj"); ap.add_argument("out")
ap.add_argument("--cell", type=float, default=0.10); ap.add_argument("--grad_max", type=float, default=0.35); ap.add_argument("--ng_ratio", type=float, default=1.0); ap.add_argument("--base", type=int, default=3, help="기울기 기선(셀)")
ap.add_argument("--mark_dI", type=float, default=25.0); ap.add_argument("--mark_ratio", type=float, default=0.15); ap.add_argument("--tol", type=float, default=0.08); ap.add_argument("--min_px", type=int, default=5)
ap.add_argument("--traj_r", type=float, default=30.0); ap.add_argument("--rgb_votes", help="rgb_bev_vote.py 의 npz: RGB 분할 road 표로 drivable 을 확인된 도로로 제한"); ap.add_argument("--road_min", type=float, default=0.6); ap.add_argument("--road_votes", type=int, default=3)
ap.add_argument("--min_width", type=float, default=2.0, help="이보다 좁은 통로는 주행불가 (지름, m; 열림 연산)"); ap.add_argument("--parking", default="keep", choices=["keep", "drop"], help="keep: 주차 차량 자리(차량 높이의 비지면, drivable 에 인접)를 도로에 포함"); ap.add_argument("--rgb_unknown", default="drop", choices=["drop", "keep"], help="RGB 표가 없는 셀 처리"); ap.add_argument("--min_hole", type=float, default=4.0, help="메울 구멍 면적 m²"); ap.add_argument("--step_min", type=float, default=0.05)
ap.add_argument("--ceiling", type=float, default=0.0, help=">0 이면 지면(가장 가까운 지면 셀)보다 이 높이 이상인 비지면 점(천장·배관)을 버린다. 지하주차장용 (예: 2.2)")
a = ap.parse_args(); X_OFF, Y_OFF = 199000.0, 556000.0
las = laspy.read(a.las); x, y, z, c = np.asarray(las.x), np.asarray(las.y), np.asarray(las.z), np.asarray(las.classification); inten = np.asarray(las.intensity).astype(np.float32)
x0, y0 = x.min() - 1, y.min() - 1; W, H = int((x.max() - x0) / a.cell) + 2, int((y.max() - y0) / a.cell) + 2
ix = ((x - x0) / a.cell).astype(np.int32); iy = ((y - y0) / a.cell).astype(np.int32)
def accum(mask, val=None):
    out = np.zeros((H, W), np.float32); np.add.at(out, (iy[mask], ix[mask]), 1 if val is None else val[mask]); return out
if a.ceiling > 0:   # 천장 제거: 셀별 지면 최저 높이(없으면 가장 가까운 지면 셀) 기준 상대 높이
    gm0 = (c == 1) | (c == 2); zg0 = np.full((H, W), np.inf, np.float32); np.minimum.at(zg0, (iy[gm0], ix[gm0]), z[gm0].astype(np.float32))
    _, (ri0, ci0) = ndi.distance_transform_edt(np.isinf(zg0), return_indices=True); zg0 = zg0[ri0, ci0]
    keep = gm0 | (z - zg0[iy, ix] < a.ceiling)
    print(f"천장 제거(>{a.ceiling} m): {int((~keep).sum()):,} / {len(z):,} 점")
    x, y, z, c, inten, ix, iy = x[keep], y[keep], z[keep], c[keep], inten[keep], ix[keep], iy[keep]
gm = (c == 1) | (c == 2); cnt_g = accum(gm); zsum = accum(gm, z); isum = accum(gm, inten)
cnt_low = accum(c == 3); cnt_obj = accum(c == 4); cnt_ng = cnt_low + cnt_obj; cnt_any = cnt_g + cnt_ng + accum(c == 5)
zg = np.where(cnt_g > 0, zsum / np.maximum(cnt_g, 1), np.nan).astype(np.float32); mean_i = np.where(cnt_g > 0, isum / np.maximum(cnt_g, 1), 0).astype(np.float32)
# 빈 셀 메움(2회 이웃 평균) + 3x3 중앙값
has = cnt_g > 0; zf = np.where(has, zg, 0).astype(np.float32)
for _ in range(2):
    s = cv2.blur(zf, (3, 3)); n = cv2.blur(has.astype(np.float32), (3, 3)); fill = (~has) & (n > 0)
    zf[fill] = (s / np.maximum(n, 1e-6))[fill]; has = has | fill
zf = cv2.medianBlur(zf, 5)
b = a.base; gx = np.zeros_like(zf); gy = np.zeros_like(zf)
gx[:, b:-b] = (zf[:, 2 * b:] - zf[:, :-2 * b]) / (2 * b * a.cell); gy[b:-b, :] = (zf[2 * b:, :] - zf[:-2 * b, :]) / (2 * b * a.cell)
grad = np.hypot(gx, gy); grad[~has] = 9.0
# 장벽 = 비지면(연석·물체) 점이 지면 점 대비 충분한 셀(+1 셀 팽창).  지면 z 는 pass 간 5–13 cm 층이 져서(georef/SLAM z 잔차) 기울기는 급경사(제방 등) 제거에만 쓴다.
#   지나가는 차량은 다른 시점에 그 아래 지면이 관측되므로(cnt_g 큼) 장벽이 아니다: 장벽 = (low 점이 지면 점 이상: 연석면·관목·기둥) 또는 (비지면 있고 지면 거의 없음: 주차 차량·벽)
barrier = ((cnt_low >= 3) & (cnt_low >= a.ng_ratio * cnt_g)) | ((cnt_ng >= 3) & (cnt_g <= 2))
barrier = cv2.dilate(barrier.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
flat = has & (grad < a.grad_max) & ~barrier
flat = cv2.morphologyEx(flat.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
lab, n = ndi.label(flat); T = np.loadtxt(a.traj); P = T[:, 1:3] + [X_OFF, Y_OFF]; hd = np.unwrap(np.arctan2(*(np.diff(P, axis=0)[:, ::-1].T)))
hd = np.r_[hd, hd[-1]]
tc, tr = np.clip(((P[:, 0] - x0) / a.cell).astype(int), 0, W - 1), np.clip(((P[:, 1] - y0) / a.cell).astype(int), 0, H - 1)
seed_ids = np.unique(lab[tr, tc]); seed_ids = seed_ids[seed_ids > 0]
drv = np.isin(lab, seed_ids)
print(f"has {has.sum()*a.cell**2:.0f} m²  flat {flat.sum()*a.cell**2:.0f} m²  seed comps {len(seed_ids)} area {drv.sum()*a.cell**2:.0f} m²", flush=True)
# 궤적에서 traj_r 이내로 제한
dist = ndi.distance_transform_edt(~np.isin(np.arange(H * W).reshape(H, W), [])) if False else None
tmask = np.zeros((H, W), bool); tmask[tr, tc] = True; dtraj = ndi.distance_transform_edt(~tmask) * a.cell
drv &= dtraj < a.traj_r
print(f"after traj_r {drv.sum()*a.cell**2:.0f} m²", flush=True)
drv = remove_small_holes(drv, int(a.min_hole / a.cell ** 2)); drv = cv2.morphologyEx(drv.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)).astype(bool)
lab2, _ = ndi.label(drv); ids = np.unique(lab2[tr, tc]); drv = np.isin(lab2, ids[ids > 0])
if a.rgb_votes:   # RGB 확인: road 표 비율 ≥ road_min (표 ≥ road_votes) 인 셀만. 표 없는 셀은 drop(기본)/keep
    V = np.load(a.rgb_votes); vc = float(V["cell"]); road, nonroad = V["road"].astype(np.float32), V["nonroad"].astype(np.float32); tot = road + nonroad
    ratio = np.where(tot > 0, road / np.maximum(tot, 1), 0); rgb_ok = (tot >= a.road_votes) & (ratio >= a.road_min); rgb_unk = tot < a.road_votes
    rgb_ok = cv2.morphologyEx(rgb_ok.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)).astype(bool)      # 표 희소 구멍 메움
    def to_grid(img):   # 투표 래스터(원점 x0v,y0v, 셀 vc) → 이 래스터(x0,y0,cell)
        gx = ((x0 + (np.arange(W) + 0.5) * a.cell - float(V["x0"])) / vc).astype(int); gy = ((y0 + (np.arange(H) + 0.5) * a.cell - float(V["y0"])) / vc).astype(int)
        gx = np.clip(gx, 0, img.shape[1] - 1); gy = np.clip(gy, 0, img.shape[0] - 1); return img[gy][:, gx]
    okg, unk = to_grid(rgb_ok), to_grid(rgb_unk); before = drv.sum()
    drv &= okg | (unk if a.rgb_unknown == "keep" else False)
    print(f"RGB 확인: drivable {before*a.cell**2:.0f} → {drv.sum()*a.cell**2:.0f} m² (표 없는 셀 {unk[drv | (before > 0)].mean()*100:.0f}% {a.rgb_unknown})", flush=True)
if a.parking == "keep":   # 주차 레인 포함: 차량 높이(0.3–2.3 m) 비지면 덩어리로 지면이 안 보이는 셀을, drivable 에 3 m 이내로 붙어 있으면 도로로 본다 (담·건물·수목은 더 높거나 high 점이 있어 제외)
    zsum_ng = accum((c == 3) | (c == 4), z); zmax_ng = np.full((H, W), -np.inf, np.float32); mk = (c == 3) | (c == 4); np.maximum.at(zmax_ng, (iy[mk], ix[mk]), z[mk])
    cnt_high = accum(c == 5); _, (ri, ci) = ndi.distance_transform_edt(~has, return_indices=True); zg_near = zf[ri, ci]      # 가장 가까운 지면 셀의 높이
    car_like = (cnt_ng >= 3) & (cnt_g <= 2) & (cnt_high == 0) & (zmax_ng - zg_near > 0.3) & (zmax_ng - zg_near < 2.3)
    car_like = cv2.morphologyEx(car_like.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)).astype(bool)
    near = cv2.dilate(drv.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(3.0 / a.cell) | 1,) * 2)).astype(bool)
    lab_c, _ = ndi.label(car_like); touch = np.unique(lab_c[near & car_like]); add = np.isin(lab_c, touch[touch > 0])
    comp_area = ndi.sum(np.ones_like(lab_c), lab_c, index=np.arange(lab_c.max() + 1)) * a.cell ** 2; add &= (comp_area[lab_c] >= 3.0) & (comp_area[lab_c] <= 120.0)   # 차 1대(≥3 m²) ~ 여러 대 묶음(≤120 m²)
    before = drv.sum(); drv = drv | add; drv = cv2.morphologyEx(drv.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(1.0 / a.cell) | 1,) * 2)).astype(bool)
    drv = remove_small_holes(drv, int(a.min_hole / a.cell ** 2)); lab4, _ = ndi.label(drv); ids = np.unique(lab4[tr, tc]); drv = np.isin(lab4, ids[ids > 0])
    print(f"주차 레인 포함: {before*a.cell**2:.0f} → {drv.sum()*a.cell**2:.0f} m² (차량형 덩어리 {len(touch[touch > 0])})", flush=True)
if a.min_width > 0:   # 차량 폭보다 좁은 통로 제거: 지름 min_width 원형 열림
    r = max(1, int(round(a.min_width / 2 / a.cell))); se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    before = drv.sum(); drv = cv2.morphologyEx(drv.astype(np.uint8), cv2.MORPH_OPEN, se).astype(bool)
    lab3, _ = ndi.label(drv); ids = np.unique(lab3[tr, tc]); drv = np.isin(lab3, ids[ids > 0])
    print(f"폭 {a.min_width} m 열림: {before*a.cell**2:.0f} → {drv.sum()*a.cell**2:.0f} m²", flush=True)
cv2.imwrite(a.out + "_drv.png", (drv * 255).astype(np.uint8)[::-1])
print(f"raster {W}x{H}  drivable {drv.sum() * a.cell ** 2:.0f} m²", flush=True)
def to_xy(rc): return np.c_[x0 + (rc[:, 1] + 0.5) * a.cell, y0 + (rc[:, 0] + 0.5) * a.cell]
rows = []
# --- drivable 폴리곤 + 경계 분류
cnts, _ = cv2.findContours(drv.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
# drivable 폴리곤: RETR_CCOMP 계층으로 바깥 경계(부모 없음) + 구멍(자식)을 한 Polygon 으로 (구멍을 별도 폴리곤으로 쓰던 버그 수정, 2026-11-20)
hier = _[0] if _ is not None else np.zeros((0, 4), int)
for i_, cnt in enumerate(cnts):
    if hier[i_][3] != -1 or len(cnt) < 20: continue
    ext_xy = to_xy(cnt[:, 0, :][:, ::-1]); holes = []
    j_ = hier[i_][2]
    while j_ != -1:
        if len(cnts[j_]) >= 20:
            hp = Polygon(to_xy(cnts[j_][:, 0, :][:, ::-1]))
            if hp.area >= 1.0: holes.append(np.asarray(hp.exterior.coords))
        j_ = hier[j_][0]
    pg = Polygon(ext_xy, holes).buffer(0)
    if pg.area < 5: continue
    rows.append(dict(geometry=pg.simplify(a.tol), cls="drivable", kind="", length=float(pg.exterior.length) if pg.geom_type == "Polygon" else float(pg.length), dashed=0))
inner = cv2.erode(drv.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool); outer = cv2.dilate(drv.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool) & ~drv
z_in = np.where(inner, zf, np.nan); z_out = np.where(outer & has, zf, np.nan)
def ring_mean(img, r):  # (2r+1) 창 nanmean
    v = np.nan_to_num(img); m = (~np.isnan(img)).astype(np.float32); k = np.ones((2 * r + 1, 2 * r + 1), np.float32)
    return cv2.filter2D(v, -1, k) / np.maximum(cv2.filter2D(m, -1, k), 1e-6), cv2.filter2D(m, -1, k) > 0
zi, oki = ring_mean(z_in, 4); zo, oko = ring_mean(z_out, 4); ng_near = cv2.dilate(barrier.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
any_near = cv2.dilate((cnt_any > 0).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
for cnt in cnts:
    pts = cnt[:, 0, :][:, ::-1]                       # (row, col)
    if len(pts) < 20: continue
    xy = to_xy(pts); pg = Polygon(xy)
    if pg.area < 5: continue
    # 경계 종류: 바깥 셀 기준
    r_, c_ = pts[:, 0], pts[:, 1]
    step = zo[r_, c_] - zi[r_, c_]
    kind = np.full(len(pts), "flat", object)
    kind[(oko[r_, c_]) & (np.abs(step) >= a.step_min)] = "curb"
    kind[ng_near[r_, c_] & (kind != "curb")] = "obstacle"
    kind[~any_near[r_, c_] | ~oko[r_, c_] & ~ng_near[r_, c_]] = "edge"          # 바깥에 점이 없음 = 측정 범위 끝
    # 같은 kind 연속 구간으로 자르기 (5 m 중앙값 평활)
    k_id = {"curb": 0, "obstacle": 1, "flat": 2, "edge": 3}; kv = np.array([k_id[k] for k in kind]); win = int(5.0 / a.cell) | 1
    kv = ndi.median_filter(kv, size=win, mode="wrap"); kname = np.array(["curb", "obstacle", "flat", "edge"])[kv]
    brk = np.r_[0, np.nonzero(kname[1:] != kname[:-1])[0] + 1, len(kname)]
    for s0, s1 in zip(brk[:-1], brk[1:]):
        if kname[s0] == "edge" or s1 - s0 < 10: continue
        ls = LineString(xy[s0:s1]).simplify(a.tol)
        if ls.length >= 1.0: rows.append(dict(geometry=ls, cls="road_boundary", kind=str(kname[s0]), length=float(ls.length), dashed=0))
# --- 노면표시 (drivable 내부): 스캔별 intensity 라벨(class 2) 의 셀 비율 — 도로 위에서는 신뢰할 만하고(잔디·화단 오검출은 drivable 밖이라 제외됨),
#   지도 전체 intensity top-hat 은 도로 위 실제 표시에 대해 대비가 낮아 보조로만(OR, 더 높은 문턱) 쓴다.
inside = cv2.erode(drv.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
cnt_m = accum(c == 2); ratio = cnt_m / np.maximum(cnt_g, 1)
m_lab = (cnt_m >= 1) & (ratio >= a.mark_ratio)
filled = cv2.morphologyEx(mean_i, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)); kk = int(round(1.0 / a.cell)) | 1
bg = cv2.morphologyEx(filled, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kk, kk))); tophat = filled - bg
m_th = (tophat > a.mark_dI) & (cnt_g > 0)
m = (m_lab | m_th) & inside
print(f"marking px: label {(m_lab & inside).sum()}  tophat {(m_th & inside).sum()}  union {m.sum()}", flush=True)
m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)); m = remove_small_objects(m.astype(bool), a.min_px)
tree = cKDTree(P)
def rel_angle(ls):
    p = np.asarray(ls.coords); d = p[-1] - p[0]; ang = np.arctan2(d[1], d[0]); _, j = tree.query(p.mean(0)); dd = (ang - hd[j] + np.pi / 2) % np.pi - np.pi / 2
    return abs(np.degrees(dd))
marks = []; along = []
for rc in trace(skeletonize(m)):
    ls = LineString(to_xy(rc)).simplify(a.tol)
    if ls.length < 0.6: continue
    d = rel_angle(ls); L = ls.length
    if d < 25 and L >= 0.6: along.append(dict(geometry=ls, length=float(L), angle=float(d)))
    elif d > 60 and 1.5 <= L < 12: marks.append(dict(geometry=ls, cls="transverse", kind="", length=float(L), angle=float(d), dashed=0))
    else: marks.append(dict(geometry=ls, cls="marking_other", kind="", length=float(L), angle=float(d), dashed=0))
# 진행방향 조각: 2.5 m 이내로 이어지는 묶음 → 한 차선선.  단일 조각 길이 ≥ 4 m 이면 solid, 조각 ≥ 3개(각 < 4 m) 이면 dashed(Broken)
if along:
    u = unary_union([r["geometry"].buffer(1.25) for r in along]); comps = [u] if u.geom_type == "Polygon" else list(u.geoms)
    for pg in comps:
        mem = [r for r in along if r["geometry"].intersects(pg)]
        if not mem: continue
        pts = np.vstack([np.asarray(r["geometry"].coords) for r in mem]); ctr = pts.mean(0); _, _, vt = np.linalg.svd(pts - ctr, full_matrices=False); ax = vt[0]
        order = np.argsort((pts - ctr) @ ax); line = LineString(pts[order]).simplify(0.15)
        tot = sum(r["length"] for r in mem); span = line.length; width = np.abs((pts - ctr) @ vt[1]).max()
        if width > 0.4 or np.std([r["angle"] for r in mem]) > 15:          # 지그재그 묶음(화단 가장자리 등) 은 차선선이 아니다
            for r in mem: marks.append(dict(geometry=r["geometry"], cls="marking_other", kind="", length=r["length"], angle=r["angle"], dashed=0))
            continue
        if len(mem) >= 3 and tot < 0.7 * span and span >= 4: cls, dashed = "lane_divider", 1
        elif span >= 4 and tot >= 0.7 * span: cls, dashed = "lane_divider", 0
        elif span >= 2.0: cls, dashed = "lane_divider", int(len(mem) >= 2)
        else: cls, dashed = "marking_other", 0
        marks.append(dict(geometry=line, cls=cls, kind="", length=float(span), angle=float(np.mean([r["angle"] for r in mem])), dashed=dashed))
tr_ = [r for r in marks if r["cls"] == "transverse"]
if len(tr_) >= 3:
    u = unary_union([r["geometry"].buffer(0.8) for r in tr_]); polys = [u] if u.geom_type == "Polygon" else list(u.geoms)
    for pg in polys:
        inside_ = [r for r in tr_ if r["geometry"].intersects(pg)]
        if len(inside_) >= 3 and pg.area >= 4:
            for r in inside_: r["cls"] = "crosswalk_stripe"
            marks.append(dict(geometry=pg.convex_hull, cls="crosswalk", kind="", length=float(pg.length), angle=0.0, dashed=0))
for r in marks:
    if r["cls"] == "transverse": r["cls"] = "stop_line" if r["length"] >= 2.5 else "marking_other"
rows += marks
if os.path.exists(a.out): os.remove(a.out)
gdf = gpd.GeoDataFrame(rows, crs="EPSG:5186")
for cls in sorted(set(gdf["cls"])): gdf[gdf["cls"] == cls].drop(columns=["cls"]).to_file(a.out, layer=cls, driver="GPKG")
print(a.out, {cls: int((gdf["cls"] == cls).sum()) for cls in sorted(set(gdf["cls"]))}, "road_boundary kinds", gdf[gdf["cls"] == "road_boundary"]["kind"].value_counts().to_dict(), "lane_divider dashed", int(gdf[gdf["cls"] == "lane_divider"]["dashed"].sum()))
