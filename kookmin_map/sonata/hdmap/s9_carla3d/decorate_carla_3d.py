"""국민대 CARLA 3D 월드 외관: 땅 색(정사영상), 나무(점군 높이 + 정사영상 수관), 연석, 건물 외벽색·창 띠·지붕색 (2026-12-02)
엔진 기본 메시(/Engine/BasicShapes/Plane·Cube)는 색 텍스처가 먹지 않아(시험: sonata/hdmap/s9_carla3d/test/mesh_probe.py) 색은 모두
CARLA SM_Plane(scale 1 = 폭 12 m(Y) × 높이 10 m(Z) × 두께 0.2 m(X), 기준점 가운데, test/plane_bbox.py; apply_color_texture 가능)으로 그린다.
크기 s 판의 두께는 0.02 s → 겹치는 판(외벽 위 창, 땅 윗면)은 반두께 0.01 s 를 오프셋에 넣는다. 칠은 −X 쪽 면에만 먹고 +X 면은 빨강 (test/face_probe.py)
→ 세운 판은 보이는 쪽이 −X 가 되게 yaw 를 정하고, 땅은 pitch −90 (−X 가 위).
입력: MAP/carla_props.json (make_carla_3d.py 출력, 땅 타일 8번째 태그 ground/surface), deco/ortho_map.{png,json} (지도 프레임 0.25 m 정사영상),
      교내 점군(나무 높이)
출력: MAP/carla_props.json 에 palette(색 목록), planes([x, y, z, pitch, yaw, roll, 크기 m, 색 번호]) 추가, 색칠한 땅 타일은 terrain 에서 planes 로 옮김,
      나무는 props 에 추가. 처음 실행 때 원본을 carla_props_base.json 으로 남기고 다시 돌리면 그것에서 시작 (멱등).
  (sv 컨테이너) python3 sonata/hdmap/s9_carla3d/decorate_carla_3d.py [--map /root/autoware_data/maps/Kookmin_carla_3d_v2] [--no_windows]
좌표: CARLA (x, y) = 지도 (x, −y). 정사영상 픽셀 (r, c) 중심 = 지도 (x0 + (c + .5) res, y1 − (r + .5) res)."""
import argparse, json, math, os, shutil, hashlib, numpy as np, cv2, carla
from scipy import ndimage
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(); ap.add_argument("--map", default="/root/autoware_data/maps/Kookmin_carla_3d_v2")
ap.add_argument("--ortho", default=os.path.join(HERE, "deco/ortho_map.png")); ap.add_argument("--pcd", default="/root/autoware_data/maps/Kookmin/pointcloud_map.pcd")
ap.add_argument("--gwin", type=float, default=4.0, help="땅 색 중앙값 최소 반경 (m)")
ap.add_argument("--k", type=int, default=24, help="땅·지붕 색 군집 수 (색마다 텍스처 한 번)"); ap.add_argument("--no_windows", action="store_true")
ap.add_argument("--tree_step", type=float, default=6.0, help="나무 간격 (m)"); ap.add_argument("--seed", type=int, default=0); a = ap.parse_args()
rng = np.random.default_rng(a.seed)
F = os.path.join(a.map, "carla_props.json"); B = os.path.join(a.map, "carla_props_base.json")
if not os.path.exists(B): shutil.copy(F, B)
pj = json.load(open(B))

# ------------------------------------------------------------------ 회전: UE 행렬 ↔ carla.Rotation
def M(r): return np.array(carla.Transform(carla.Location(), r).get_matrix())[:3, :3]
def rot_from(R):
    return (math.degrees(math.asin(float(np.clip(R[2, 0], -1, 1)))), math.degrees(math.atan2(R[1, 0], R[0, 0])), math.degrees(math.atan2(-R[2, 1], R[2, 2])))
BASE = M(carla.Rotation(pitch=-90))            # SM_Plane 은 세로 판 → pitch −90 이면 색 면이 위

# ------------------------------------------------------------------ 정사영상
g = json.load(open(a.ortho.replace(".png", ".json"))); OI = cv2.cvtColor(cv2.imread(a.ortho), cv2.COLOR_BGR2RGB).astype(np.float32)
H_, W_ = OI.shape[:2]
def o_rc(xm, ym): return (g["y1"] - ym) / g["res"] - 0.5, (xm - g["x0"]) / g["res"] - 0.5
def ortho_med(xm, ym, half):
    r, c = o_rc(xm, ym); h = max(1, int(half / g["res"]))
    r0, r1, c0, c1 = int(r) - h, int(r) + h + 1, int(c) - h, int(c) + h + 1
    if r1 <= 0 or c1 <= 0 or r0 >= H_ or c0 >= W_: return None
    P = OI[max(r0, 0):r1, max(c0, 0):c1].reshape(-1, 3); return np.median(P, axis=0)
# 화이트밸런스: 위성 영상은 대기 때문에 청록으로 치우침 → 도로 중심(아스팔트 = 무채색) 픽셀 중앙값이 회색이 되도록 채널 이득
_cm0 = carla.Map("k", open(os.path.join(a.map, "carla_map.xodr")).read())
_rs = [ortho_med(w.transform.location.x, -w.transform.location.y, 0.5) for w in _cm0.generate_waypoints(4.0) if w.transform.location.z > -2.0]
_rs = np.median(np.array([c for c in _rs if c is not None]), axis=0); WB = _rs.mean() / _rs
print("도로 중앙값 RGB", np.round(_rs), "→ 이득", np.round(WB, 3))
def tone(c):
    """위성 영상 → 렌더 확산색: 화이트밸런스, 짙은 그림자만 조금 밝힘, 채도 ×1.25"""
    c = np.clip(np.asarray(c, float) * WB, 0, 255) / 255.0; v = c.max()
    if v < 0.25: c = c * (0.25 / max(v, 1e-3))
    m = c.mean(); c = m + (c - m) * 1.25; return np.clip(c * 255, 0, 255)

# ------------------------------------------------------------------ 1) 땅 타일 색 (ground = 교내 땅, surface = 주차장 지붕 윗면 = 운동장·농구장)
def size_eff(t):
    k = 1.08 / max(0.65, abs(math.cos(math.radians(t[3])) * math.cos(math.radians(t[4])))); return round(t[5] * k, 1)
keep, col_t, idx_t = [], [], []
for t in pj["terrain"]:
    if len(t) > 7 and t[7] in ("ground", "surface"):
        c = ortho_med(t[0], -t[1], max(t[5] / 2, a.gwin))                       # 최소 a.gwin m 반경 중앙값 → 이웃 타일 색이 고르게
        if c is not None: idx_t.append(t); col_t.append(tone(c)); continue
    keep.append(t)

# ------------------------------------------------------------------ 2) 건물: 기둥(같은 x, y 의 정육면체 묶음)마다 바깥 면·지붕
cubes = pj["cubes"]; byb = {}
for c in cubes: byb.setdefault(c[5] if len(c) > 5 else -1, []).append(c)
def facade_style(bi):
    b = pj["buildings"][bi] if 0 <= bi < len(pj["buildings"]) else {}
    hsh = int(hashlib.md5(str(bi).encode()).hexdigest(), 16)
    if b.get("kmu"):   # 국민대 건물: 밝은 화강석 (일부 붉은 벽돌), 청회색 유리 띠
        wall = [(200, 196, 188), (188, 186, 180), (206, 200, 186), (150, 92, 76)][hsh % 4 if hsh % 5 else 3]
        return wall, (58, 78, 98)
    wall = [(176, 128, 100), (196, 176, 150), (160, 115, 90), (210, 200, 184), (150, 150, 146)][hsh % 5]
    return wall, (62, 70, 78)
planes_fixed = []        # (x, y, z, pitch, yaw, roll, size, rgb)
roof_items = []          # (x, y, z, size) → 정사영상 색
nf = nw = 0
for bi, cs in byb.items():
    wall, glass = facade_style(bi)
    cols = {}
    for x, y, z, yw, s, *_ in cs: cols.setdefault((round(x, 2), round(y, 2)), []).append((z, yw, s))
    ctr = np.array(list(cols.keys())); kd = cKDTree(ctr)
    for (x, y), L in cols.items():
        yw, s = L[0][1], L[0][2]; zb = min(z for z, *_ in L) - s / 2; zt = max(z for z, *_ in L) + s / 2
        for k in range(4):
            th = math.radians(yw + 90 * k); n = np.array([math.cos(th), math.sin(th)])
            nb = kd.query_ball_point([x + n[0] * s, y + n[1] * s], s * 0.45)
            if nb: continue                                                       # 옆 기둥과 맞닿은 면 (안쪽)
            d_f = s / 2 + 0.01 * s + 0.01; out_f = d_f + 0.01 * s                  # 외벽판 중심·바깥면 (반두께 0.01 s)
            px, py = x + n[0] * d_f, y + n[1] * d_f
            for zc in sorted(set(list(np.arange(zb + s / 2, zt - s / 2, s)) + [max(zb + s / 2, zt - s / 2)])):   # 세로로 s 판을 쌓고 맨 위는 지붕선에 맞춤
                planes_fixed.append((px, py, zc, 0.0, yw + 90 * k + 180, 0.0, s, wall)); nf += 1
            if not a.no_windows:                                                   # 층마다 유리 띠: 1.4 m 정사각 판을 면 폭만큼
                # 면(기둥 한 면)·층마다 큰 유리 1 장 (판 수 = 그리기 호출 수 → 서버 fps. 1.4 m 창 여러 장은 1.7 만 장이라 5 fps 까지 떨어졌음)
                wsz = round(min(2.6, 0.6 * s), 2); off = [0.0]; d_w = out_f + 0.01 * wsz + 0.02
                tx_, ty_ = -n[1], n[0]
                for fz in np.arange(zb + 2.0, zt - 1.2, 3.6):
                    for o in off:
                        planes_fixed.append((x + n[0] * d_w + tx_ * o, y + n[1] * d_w + ty_ * o, fz, 0.0, yw + 90 * k + 180, 0.0, wsz, glass)); nw += 1
        roof_items.append((x, y, zt + 0.03, s, bi))
col_r = [tone(ortho_med(x, -y, s / 2) if ortho_med(x, -y, s / 2) is not None else (170, 170, 165)) for x, y, _, s, _b in roof_items]
_rb = {}                                                                          # 지붕은 건물마다 한 색 (기둥마다 다르면 지붕이 얼룩 타일로 보임)
for c_, (_, _, _, _, b_) in zip(col_r, roof_items): _rb.setdefault(b_, []).append(c_)
_rb = {b_: np.median(np.array(v), axis=0) for b_, v in _rb.items()}; col_r = [_rb[it[4]] for it in roof_items]
print(f"건물 외벽 판 {nf}, 창 판 {nw}, 지붕 판 {len(roof_items)}")

# ------------------------------------------------------------------ 3) 색 군집 (땅 + 지붕) → 팔레트
X = np.array(col_t + col_r, np.float32)
crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.5)
_, lab, cen = cv2.kmeans(X, a.k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
palette = [list(map(int, np.round(c))) for c in cen]; lab = lab.ravel()
def pal_idx(rgb):
    rgb = list(map(int, rgb))
    if rgb not in palette: palette.append(rgb)
    return palette.index(rgb)
# 땅 타일 병합: 같은 색·거의 평평(기울기 < 2.5°)·높이 차 < 0.25 m 인 2×2 형제 타일 → 부모 타일 1 장 (2→4→…→32 m)
x0g = next((t[0] - t[5] / 2 for t in idx_t if t[5] >= 7.9), 0.0); y0g = next((t[1] - t[5] / 2 for t in idx_t if t[5] >= 7.9), 0.0)
cur = [(t, int(l)) for t, l in zip(idx_t, lab[:len(idx_t)])]
for S_ in (2.0, 4.0, 8.0, 16.0):
    grp, rest = {}, []
    for t, l in cur:
        if abs(t[5] - S_) < 0.05 and abs(t[3]) < 2.5 and abs(t[4]) < 2.5:
            key = (math.floor((t[0] - x0g) / (2 * S_)), math.floor((t[1] - y0g) / (2 * S_)), l); grp.setdefault(key, []).append((t, l))
        else: rest.append((t, l))
    nxt = []
    for (i_, j_, l), L in grp.items():
        zs = [t[2] for t, _ in L]
        if len(L) == 4 and max(zs) - min(zs) < 0.25:
            t0 = L[0][0]; nxt.append(([x0g + (i_ + 0.5) * 2 * S_, y0g + (j_ + 0.5) * 2 * S_, round(float(np.mean(zs)), 3), 0.0, 0.0, 2 * S_] + list(t0[6:]), l))
        else: rest += L
    cur = rest + nxt
print(f"땅 타일 병합 {len(idx_t)} → {len(cur)}")
planes = []; n_ground = len(cur)
for t, l in cur:
    p, y_, r = rot_from(M(carla.Rotation(pitch=t[3], yaw=0.0, roll=t[4])) @ BASE)
    se = size_eff(t); planes.append([t[0], t[1], round(t[2] - 0.01 * se, 3), round(p, 3), round(y_, 3), round(r, 3), se, int(l)])   # 윗면 = 타일 높이 (반두께만큼 내림)
for (x, y, z, s, _b), l in zip(roof_items, lab[len(idx_t):]):
    p, y_, r = rot_from(M(carla.Rotation()) @ BASE); planes.append([round(x, 2), round(y, 2), round(z, 3), round(p, 3), round(y_, 3), round(r, 3), s, int(l)])
for x, y, z, p, yw, r, s, rgb in planes_fixed:
    planes.append([round(x, 3), round(y, 3), round(z, 3), p, round(yw, 3), r, round(s, 2), pal_idx(rgb)])

# ------------------------------------------------------------------ 4) 연석: 바깥 차로 가장자리 (옆에 다른 주행 차로가 없는 쪽), 교차로·주차장 제외
xodr = open(os.path.join(a.map, "carla_map.xodr")).read(); cm = carla.Map("k", xodr)
CURB = pal_idx((178, 176, 170)); ncurb = 0; road_pts = []
for w in cm.generate_waypoints(1.5):                                           # 1.5 m 판 (SM_Plane 폭 = 1.2 × 크기). 4 m 판은 굽은 길·갈림길에서 차로로 튀어나와 ego 가 걸렸음 (2026-12-03)
    L = w.transform.location; road_pts.append((L.x, L.y, w.lane_width))
    if w.is_junction or L.z < -2.0 or w.lane_type != carla.LaneType.Driving: continue
    f = w.transform.get_forward_vector(); rv = w.transform.get_right_vector(); yw = w.transform.rotation.yaw
    for sgn in (1, -1):                                                     # +1 오른쪽, −1 왼쪽 가장자리
        e = w.lane_width / 2
        q = carla.Location(L.x + rv.x * sgn * (e + 0.8), L.y + rv.y * sgn * (e + 0.8), L.z)
        o = cm.get_waypoint(q, project_to_road=False, lane_type=carla.LaneType.Driving)
        if o is not None: continue                                          # 바깥에 다른 주행 차로 (대향 차로·이웃 도로)
        o2 = cm.get_waypoint(q, project_to_road=True, lane_type=carla.LaneType.Driving)
        if o2 is not None and o2.is_junction and o2.transform.location.distance(q) < 2.5: continue   # 교차로 입구
        cx, cy = L.x + rv.x * sgn * (e + 0.05), L.y + rv.y * sgn * (e + 0.05)
        planes.append([round(cx, 3), round(cy, 3), round(L.z + 0.15 - 0.75, 3), 0.0, round(yw + 90 * sgn, 3), 0.0, 1.5, CURB]); ncurb += 1
print(f"연석 판 {ncurb}")

# ------------------------------------------------------------------ 5) 나무: 수관 = (점군: 지면 위 3 m 이상) 또는 (점군 없는 곳: 정사영상 녹색·어둡고 거친 질감)
RP = np.array(road_pts); kd_road = cKDTree(RP[:, :2])
bld = np.array([[c[0], c[1], c[4]] for c in cubes]) if cubes else np.zeros((0, 3)); kd_b = cKDTree(bld[:, :2]) if len(bld) else None
G = np.array([[t[0], t[1], t[2]] for t in pj["terrain"] if len(t) > 7 and t[7] in ("ground", "surface")]); kd_g = cKDTree(G[:, :2])
raw = open(a.pcd, "rb").read(); i0 = raw.index(b"DATA binary\n") + 12; PC = np.frombuffer(raw[i0:], np.float32).reshape(-1, 4)[:, :3].astype(float); del raw
gx0, gy0 = PC[:, 0].min(), PC[:, 1].min(); nx, ny = int((PC[:, 0].max() - gx0) // 1) + 1, int((PC[:, 1].max() - gy0) // 1) + 1
ix, iy = ((PC[:, 0] - gx0) // 1).astype(int), ((PC[:, 1] - gy0) // 1).astype(int)
zmin = np.full((nx, ny), np.inf); zmax = np.full((nx, ny), -np.inf); np.minimum.at(zmin, (ix, iy), PC[:, 2]); np.maximum.at(zmax, (ix, iy), PC[:, 2])
obs = np.isfinite(zmin); gnd = ndimage.grey_erosion(np.where(obs, zmin, 1e9), size=(9, 9)); hgt = np.where(obs, zmax - np.minimum(gnd, zmin), 0.0)
cov = ndimage.binary_dilation(obs, iterations=3)
def pcd_h(xm, ym):
    i, j = int((xm - gx0) // 1), int((ym - gy0) // 1)
    if not (0 <= i < nx and 0 <= j < ny) or not cov[i, j]: return None
    return float(hgt[max(i - 1, 0):i + 2, max(j - 1, 0):j + 2].max())
Rr, Gg, Bb = OI[..., 0] / 255, OI[..., 1] / 255, OI[..., 2] / 255
exg = 2 * Gg - Rr - Bb; val = OI.max(axis=2) / 255; gray = OI.mean(axis=2) / 255
mu = ndimage.uniform_filter(gray, 9); tex = np.sqrt(np.maximum(ndimage.uniform_filter(gray ** 2, 9) - mu ** 2, 0))   # 2 m 창 표준편차 (수관 = 거친 질감)
canopy = (exg > 0.06) & (val < 0.55) & (tex > 0.035)
canopy = ndimage.binary_opening(canopy, iterations=2)
TREES = [("Trees/SM_Maple_L_v3", 16.7), ("Trees/SM_Maple_L_v7", 16.0), ("Trees/SM_Aporosa", 15.6), ("Trees/SM_Sassafras_02", 12.8),
         ("Trees/SM_Oak_M_v1", 9.3), ("Trees/SM_Pine_M_v6", 6.7), ("Trees/SM_Pine_M_v1", 6.3)]
V = "/Game/Carla/Static/Vegetation/"
props = list(pj.get("props", [])); ntree = 0; st = a.tree_step
xs = np.arange(G[:, 0].min(), G[:, 0].max(), st); ys = np.arange(G[:, 1].min(), G[:, 1].max(), st)
for cx in xs:
    for cy in ys:
        x, y = cx + rng.uniform(-st / 3, st / 3), cy + rng.uniform(-st / 3, st / 3); xm, ym = x, -y
        dg, gi = kd_g.query([x, y])
        if dg > 6: continue                                                           # 땅 타일 없는 곳 (지도 밖·주차장 구멍)
        dr, ri = kd_road.query([x, y])
        if dr < RP[ri, 2] / 2 + 1.8: continue                                        # 차도 + 1.8 m
        if kd_b is not None:
            db, bi_ = kd_b.query([x, y])
            if db < bld[bi_, 2] * 0.75 + 1.5: continue                                # 건물
        r, c = o_rc(xm, ym)
        if not (0 <= r < H_ and 0 <= c < W_): continue
        frac = canopy[max(int(r) - 6, 0):int(r) + 7, max(int(c) - 6, 0):int(c) + 7].mean()
        h = pcd_h(xm, ym)
        if h is not None:
            if h < 3.0 or frac < 0.15: continue                                        # 점군이 있으면 높이로 (잔디·인조잔디 제외)
            ht = float(np.clip(h, 5.0, 20.0))
        else:
            if frac < 0.45: continue
            ht = float(rng.uniform(7.0, 14.0))
        cand = [m for m in TREES if 0.55 * m[1] <= ht <= 1.25 * m[1]] or TREES
        mesh, h0 = cand[rng.integers(len(cand))]; sc = round(float(np.clip(ht / h0, 0.45, 1.3)), 2)
        props.append([V + mesh + "." + mesh.split("/")[-1], round(x, 2), round(y, 2), round(float(G[gi, 2]) - 0.05, 3), round(float(rng.uniform(0, 360)), 1), sc]); ntree += 1
print(f"나무 {ntree}")

# 땅 타일이 차도 위로 튀어나오지 않게: 타일 발자국 안 차로면(중심 ± 폭/2 표본)의 최저 z − 0.08 m 아래로 윗면(기울기·반두께 포함 최고점)을 내림
#   (4 m 타일 + 높이장 ≠ xodr 도로면 → 지점 2 에서 ego 가 차로 한가운데 타일에 걸려 정지, 2026-12-03)
RS = []
for w in cm.generate_waypoints(1.0):
    if w.lane_type != carla.LaneType.Driving: continue
    L = w.transform.location; rv = w.transform.get_right_vector()
    for f_ in (-0.5, -0.25, 0.0, 0.25, 0.5): RS.append((L.x + rv.x * f_ * w.lane_width, L.y + rv.y * f_ * w.lane_width, L.z))
RS = np.array(RS); kd_rs = cKDTree(RS[:, :2]); nlow = 0
for pl in planes[:n_ground]:
    x, y, z, p_, yw_, r_, sz = pl[:7]
    idx = kd_rs.query_ball_point([x, y], sz * 0.75)
    if not idx: continue
    tilt = math.radians(max(abs(90 + p_) if abs(p_) > 45 else abs(p_), 0.0)); top = z + 0.01 * sz + sz * 0.75 * math.sin(min(max(tilt, math.radians(3.0)), 0.6))   # 기울기 추정 여유 3° 이상
    zr = float(RS[idx, 2].min()) - 0.08
    if top > zr: pl[2] = round(z - (top - zr), 3); nlow += 1
print(f"차도와 겹쳐 내린 땅 타일 {nlow}")
out = dict(pj); out["terrain"] = keep; out["palette"] = palette; out["planes"] = planes; out["props"] = props
json.dump(out, open(F, "w"))
print(f"saved {F}: 색 땅 타일 {len(idx_t)}, 남은 terrain {len(keep)}, planes {len(planes)}, 팔레트 {len(palette)}")
cv2.imwrite(os.path.join(HERE, "deco/canopy.png"), (canopy * 255).astype(np.uint8))
