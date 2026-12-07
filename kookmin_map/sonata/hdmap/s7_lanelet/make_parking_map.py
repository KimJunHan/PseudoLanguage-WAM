"""지하주차장 Autoware 지도 (주차 실험용, 지상 지도와 분리) → OUT_DIR/{lanelet2_map.osm, pointcloud_map.pcd, map_projector_info.yaml}
  - parking_lot: 통로(drivable) ∪ 주차면 을 합친 다각형 (Lanelet2 polygon, type=parking_lot, area=yes)
  - parking_space: 주차면마다 장축 중심선 linestring (type=parking_space, width=칸 폭)  — autoware_lanelet2_extension 규약
  - lanelet: 실제 주행 궤적에서 뽑은 진입·진출 경로 (경사로 포함, 폭 lane_w, 일방향). freespace planner 는 parking_lot 안에서 동작
  - pointcloud_map.pcd: 지하 라벨 점군(천장 포함, 아래층 유령 제외) 0.2 m voxel, NDT 용
  좌표: Kookmin 지도와 같은 LocalCartesianUTM 원점(37.611848630, 126.995243132), 높이 = 타원체고 − z0(광장 노면 136.502)
  sonata/slam/.venv/bin/python make_parking_map.py aisle.gpkg parking.gpkg labeled_ug.las floor.npz traj_5186.tum levels.json OUT_DIR
      [--z0 136.502 --lane_w 3.5 --entry_s 45 --voxel 0.2]"""
import os, json, argparse, numpy as np, laspy, geopandas as gpd
from pyproj import Transformer
from shapely.ops import unary_union
from shapely.geometry import LineString
ap = argparse.ArgumentParser()
for k in ("aisle", "parking", "las", "floor", "traj", "levels", "out"): ap.add_argument(k)
ap.add_argument("--z0", type=float, default=136.502); ap.add_argument("--lane_w", type=float, default=3.5); ap.add_argument("--entry_s", type=float, default=45.0)
ap.add_argument("--voxel", type=float, default=0.2); ap.add_argument("--lat0", type=float, default=37.611848630); ap.add_argument("--lon0", type=float, default=126.995243132)
ap.add_argument("--sensor_h", type=float, default=1.75)
ap.add_argument("--aisle_lane_w", type=float, default=2.75); ap.add_argument("--z_sigma", type=float, default=4.0, help="지도 요소 높이용 바닥 평활 σ(m)"); ap.add_argument("--max_turn", type=float, default=110.0, help="교차 연결 최대 회전각(도)"); ap.add_argument("--conn_bulge", type=float, default=0.0, help="교차 연결 차선 중간을 양쪽으로 넓히는 폭(m)"); ap.add_argument("--trim", type=float, default=7.0, help="교차점에서 통로 차선을 자르는 거리(m)"); ap.add_argument("--seg_len", type=float, default=10.0); ap.add_argument("--dead_trim", type=float, default=3.0); ap.add_argument("--blend", type=float, default=12.0, help="진입·진출 궤적을 통로 노드로 옮기는 구간 길이(m, 1 m 간격 점 수)"); ap.add_argument("--attach", type=float, default=4.0, help="진입·진출 궤적을 통로 중심선에 붙이는 거리(우측통행이라 궤적이 중심선에서 2–3 m 떨어짐)")
ap.add_argument("--lot_margin", type=float, default=1.0, help="parking_lot 을 주차면·통로 바깥으로 넓히는 폭(m): 주차면 깊이 5 m < 차량+계획 여유 5.7 m 라 경계에 닿지 않게 (주차면 뒤는 벽)")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); XO, YO = 199000.0, 556000.0
t2u = Transformer.from_crs("EPSG:5186", "EPSG:32652", always_xy=True); t2ll = Transformer.from_crs("EPSG:5186", "EPSG:4326", always_xy=True)
ox, oy = Transformer.from_crs("EPSG:4326", "EPSG:32652", always_xy=True).transform(a.lon0, a.lat0)
F = np.load(a.floor); FL = F["floor"]; fx0, fy0, fc = float(F["x0"]), float(F["y0"]), float(F["cell"])
def floor_z(X, Y, G_=None):   # X, Y: 실제 5186
    G_ = FL if G_ is None else G_
    i = np.clip(((np.asarray(X) - fx0) / fc).astype(int), 0, FL.shape[1] - 1); j = np.clip(((np.asarray(Y) - fy0) / fc).astype(int), 0, FL.shape[0] - 1); return G_[j, i]
# 지도 요소(lanelet·주차면·주차구역) 높이용 평활 바닥: 1 m 격자 이상값(아래층·잡음, 최대 2 m 단차)을 7 m 중앙값 + σ 2 m 가우시안으로 제거
# (시뮬레이터가 lanelet 경사로 가감속을 넣어서, 단차가 있으면 급정지·출발 불가)
from scipy.ndimage import median_filter as _mf, gaussian_filter as _gf
FLS = _gf(_mf(FL, size=9), a.z_sigma)
from scipy.ndimage import map_coordinates as _mc
def fz(X, Y):   # 평활 바닥, 쌍선형 보간 (1 m 셀 계단 → 짧은 구간 큰 경사 방지)
    X, Y = np.atleast_1d(np.asarray(X, float)), np.atleast_1d(np.asarray(Y, float))
    r = np.clip((Y - fy0) / fc - 0.5, 0, FL.shape[0] - 1); c = np.clip((X - fx0) / fc - 0.5, 0, FL.shape[1] - 1)
    v = _mc(FLS, [r, c], order=1, mode="nearest"); return v if v.size > 1 else float(v[0])

class OSM:
    def __init__(s): s.nodes, s.ways, s.rels, s.nid = [], [], [], 0
    def node(s, X, Y, Z):
        s.nid += 1; s.nodes.append((s.nid, X, Y, Z)); return s.nid
    def way(s, ids, tags):
        s.nid += 1; s.ways.append((s.nid, ids, tags)); return s.nid
    def rel(s, mem, tags):
        s.nid += 1; s.rels.append((s.nid, mem, tags)); return s.nid
    def write(s, path):
        L = ['<?xml version="1.0" encoding="UTF-8"?>', '<osm version="0.6" generator="kookmin make_parking_map.py">', '  <MetaInfo format_version="1" map_version="1"/>']
        for i, X, Y, Z in s.nodes:
            lon, lat = t2ll.transform(X, Y); ux, uy = t2u.transform(X, Y)
            L.append(f'  <node id="{i}" lat="{lat:.9f}" lon="{lon:.9f}"><tag k="local_x" v="{ux - ox:.3f}"/><tag k="local_y" v="{uy - oy:.3f}"/><tag k="ele" v="{Z - a.z0:.3f}"/></node>')
        for i, ids, tags in s.ways:
            L.append(f'  <way id="{i}">' + "".join(f'<nd ref="{n}"/>' for n in ids) + "".join(f'<tag k="{k}" v="{v}"/>' for k, v in tags.items()) + "</way>")
        for i, mem, tags in s.rels:
            L.append(f'  <relation id="{i}">' + "".join(f'<member type="way" ref="{r}" role="{ro}"/>' for r, ro in mem) + "".join(f'<tag k="{k}" v="{v}"/>' for k, v in tags.items()) + "</relation>")
        L.append("</osm>"); open(path, "w").write("\n".join(L) + "\n")
osm = OSM()

# 1) parking_lot
aisle = gpd.read_file(a.aisle, layer="drivable"); st = gpd.read_file(a.parking, layer="parking_stall")
lot = unary_union(list(aisle.geometry) + list(st.geometry)).buffer(0.6).buffer(-0.6).buffer(a.lot_margin, join_style=2)
lots = [p for p in (lot.geoms if lot.geom_type == "MultiPolygon" else [lot]) if p.area > 200]
for p in lots:
    xy = np.asarray(p.exterior.simplify(0.3).coords)[:-1]; z = fz(xy[:, 0], xy[:, 1])
    ids = [osm.node(X, Y, Z) for (X, Y), Z in zip(xy, z)]
    osm.way(ids + [ids[0]], dict(type="parking_lot", area="yes"))
print(f"parking_lot {len(lots)} 개, 면적 {sum(p.area for p in lots):,.0f} m²")

# 2) parking_space: 칸 사각형의 장축 중심선 (통로 쪽 → 안쪽)
n_sp = 0
for g, occ in zip(st.geometry, st.occupied):
    c = np.asarray(g.exterior.coords)[:4]; e = [np.linalg.norm(c[(k + 1) % 4] - c[k]) for k in range(4)]
    k = int(np.argmin(e)); m1 = (c[k] + c[(k + 1) % 4]) / 2; m2 = (c[(k + 2) % 4] + c[(k + 3) % 4]) / 2; w = min(e)
    da, db = aisle.distance(gpd.points_from_xy([m1[0]], [m1[1]])[0]).min(), aisle.distance(gpd.points_from_xy([m2[0]], [m2[1]])[0]).min()
    if db < da: m1, m2 = m2, m1
    z = fz([m1[0], m2[0]], [m1[1], m2[1]])
    osm.way([osm.node(m1[0], m1[1], z[0]), osm.node(m2[0], m2[1], z[1])], dict(type="parking_space", width=f"{w:.2f}", occupied=str(int(occ)))); n_sp += 1
print(f"parking_space {n_sp} 개")

# 3) 진입·진출 lanelet: 지하 구간 시작 직전~직후, 끝 직전~직후 궤적 (노면 = 궤적 z − 센서 높이)
T = np.loadtxt(a.traj); U = json.load(open(a.levels))["underground"]; u0, u1 = U[0][0], U[0][1]
# 라이다 x 축이 차량 전방인지 확인(전체 궤적에서 이동 방향과의 내적 부호) → 아니면 뒤집음
_q = T[:, 4:8]; _f = np.c_[1 - 2 * (_q[:, 1] ** 2 + _q[:, 2] ** 2), 2 * (_q[:, 0] * _q[:, 1] + _q[:, 3] * _q[:, 2])]
_d = np.diff(T[:, 1:3], axis=0); _mv = np.linalg.norm(_d, axis=1) > 0.05; SGN = float(np.sign(np.median((_d * _f[1:]).sum(1)[_mv])))
print(f"라이다 x 축 = 차량 {'전방' if SGN > 0 else '후방'}")
def path(t0, t1):
    m = (T[:, 0] >= t0) & (T[:, 0] <= t1); P = T[m][:, 1:4] + [XO, YO, -a.sensor_h]; q = T[m][:, 4:8]   # qx qy qz qw
    fwd = np.c_[1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2), 2 * (q[:, 0] * q[:, 1] + q[:, 3] * q[:, 2])]          # 차량 x 축(전방)의 수평 성분
    keep = [0]
    for i in range(1, len(P)):
        d = P[i, :2] - P[keep[-1], :2]
        if np.linalg.norm(d) < 1.0: continue
        if SGN * (d @ fwd[i]) < 0:                      # 후진(주차 조작) 구간: 경로에서 제외하고, 후진 시작 전 지점까지 되감음
            continue
        if len(keep) >= 2 and d @ (P[keep[-1], :2] - P[keep[-2], :2]) < 0: continue   # 되돌아가는 점
        keep.append(i)
    P = P[keep]
    # 1 m 등간격 재표본 + 가우시안 평활(σ 3 m): 후진 제거로 생긴 꺾임·급회전에서 경계선이 꼬이지 않게
    from scipy.ndimage import gaussian_filter1d
    sd = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1))]; si = np.arange(0, sd[-1], 1.0)
    R = np.c_[[np.interp(si, sd, P[:, j]) for j in range(3)]].T
    R[:, :2] = gaussian_filter1d(R[:, :2], 3.0, axis=0, mode="nearest"); return R
def offset(P, d):
    t = np.gradient(P[:, :2], axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True); n = np.c_[-t[:, 1], t[:, 0]]
    return np.c_[P[:, :2] + d * n, P[:, 2]]
# 3b) 통로 차선망: 통로 중심선 그래프(aisle_graph) → 엣지마다 양방향 차선(우측통행, 중심선 = 두 차선의 공유 경계),
#     교차점에서 trim 만큼 잘라 들어오는 차선 끝 → 나가는 차선 시작을 베지어 연결 차선으로 (U턴 제외),
#     진입로 끝·진출로 시작을 가장 가까운 통로 위치에 노드로 끼워 연결. 차선은 seg_len 이하로 쪼갬(목표 근처에서 끝나도록).
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import aisle_graph
from scipy.interpolate import interp1d
polys = [p for p in (unary_union(list(aisle.geometry)).buffer(0).geoms if unary_union(list(aisle.geometry)).buffer(0).geom_type == "MultiPolygon" else [unary_union(list(aisle.geometry)).buffer(0)]) if p.area > 200]
G = aisle_graph.build(polys)
TAG = lambda nm, ow="yes": dict(type="lanelet", subtype="road", location="urban", one_way=ow, speed_limit="10", name=nm, **{"participant:vehicle": "yes"})
LINE = dict(type="line_thin", subtype="dashed", color="white")
def nrm(P):
    t = np.gradient(P, axis=0); t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9); return np.c_[-t[:, 1], t[:, 0]]   # 왼쪽 법선
def cut(P, s0, s1):
    d = arclen(P); m = (d > s0) & (d < s1); f = interp1d(d, P, axis=0)
    return np.vstack([f(s0), P[m], f(s1)])
def arclen(P): return np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1))]
# 진입·진출 경로를 통로 그래프에 붙이기
from scipy.spatial import cKDTree
ent, ext = path(u0 - 15, u0 + a.entry_s), path(u1 - a.entry_s, u1 + 15)
allpts = np.vstack([G.edges[e]["pts"] for e in G.edges(keys=True)]); kd = cKDTree(allpts)
de, _ = kd.query(ent[:, :2]); i_e = next(i for i in range(12, len(ent)) if de[i] < a.attach)          # 진입: 처음 통로 중심선 attach m 안
dx, _ = kd.query(ext[:, :2]); i_x = max(i for i in range(0, len(ext) - 12) if dx[i] < a.attach)          # 진출: 마지막으로 attach m 안
_, je = aisle_graph.split_edge_at(G, *ent[i_e, :2], "J_entry"); _, jx = aisle_graph.split_edge_at(G, *ext[i_x, :2], "J_exit")
G.add_node("T_entry", xy=ent[0, :2]); G.add_node("T_exit", xy=ext[-1, :2])
# 궤적 끝을 통로 노드로 '꺾지' 않고 마지막 blend m 에 걸쳐 옆으로 서서히 옮김 (꺾이면 제어기가 방향 오차로 비상정지)
K = int(a.blend); w = np.clip(np.arange(i_e + 1) - (i_e - K), 0, K)[:, None] / K
Pe = ent[:i_e + 1, :2] + w * (G.nodes[je]["xy"] - ent[i_e, :2])
w2 = np.clip(K - np.arange(len(ext) - i_x), 0, K)[:, None] / K
Px = ext[i_x:, :2] + w2 * (G.nodes[jx]["xy"] - ext[i_x, :2])
from scipy.ndimage import gaussian_filter1d as _g1
# 높이: 궤적 높이 → 평활 바닥 높이로, 교차점 trim 지점(차선이 끝나는 곳)보다 앞에서 전환을 끝냄 (연결 차선과 단차 방지)
se = arclen(Pe); wz = np.clip((se - (se[-1] - a.trim - 15.0)) / 15.0, 0, 1)
ze = (1 - wz) * _g1(ent[:i_e + 1, 2], 3.0, mode="nearest") + wz * fz(Pe[:, 0], Pe[:, 1])
sx = arclen(Px); wz2 = np.clip(((a.trim + 15.0) - sx) / 15.0, 0, 1)
zx = (1 - wz2) * _g1(ext[i_x:, 2], 3.0, mode="nearest") + wz2 * fz(Px[:, 0], Px[:, 1])
G.add_edge("T_entry", je, pts=Pe, u="T_entry", oneway=True, zs=ze, name="entry")
G.add_edge(jx, "T_exit", pts=Px, u=jx, oneway=True, zs=zx, name="exit")
print(f"통로 그래프: 노드 {G.number_of_nodes()}, 엣지 {G.number_of_edges()} (진입 {i_e} m 지점·진출 {len(ext) - i_x} m 전 지점에서 연결)")
# 차선 생성
W2 = a.aisle_lane_w; ports_in, ports_out = {}, {}      # node -> [(lane_name, Lnode, Rnode, Lxy, Rxy, dir)]
nid_cache = {}
def N(X, Y, Z):
    k = (round(X, 3), round(Y, 3))
    if k not in nid_cache: nid_cache[k] = osm.node(X, Y, Z)
    return nid_cache[k]
def zfun(e):
    if "zs" in G.edges[e]: P = G.edges[e]["pts"]; d = arclen(P); zs = G.edges[e]["zs"]; return lambda Q: np.interp(arclen_q(Q, P), d, zs)
    return lambda Q: fz(Q[:, 0], Q[:, 1])
def arclen_q(Q, P):
    kd_ = cKDTree(P); _, j = kd_.query(Q[:, :2]); return arclen(P)[j]
from shapely.geometry import LineString as _LS, Point as _Pt
from shapely.ops import substring as _sub
def bound_pieces(Q, n_, dd, idx):
    """중심선 Q 를 왼쪽으로 dd 만큼 띄운 경계를 idx 분할점마다 조각으로. 급커브 안쪽은 offset_curve 가 겹침 없이 잘라 줌.
    인접 조각은 같은 끝점(같은 좌표 → 같은 노드)을 공유."""
    if abs(dd) < 1e-9: return [Q[idx[j]:idx[j + 1] + 1] for j in range(len(idx) - 1)]
    oc = _LS(Q).offset_curve(dd, quad_segs=4, join_style="round")
    if oc.geom_type == "MultiLineString": oc = max(oc.geoms, key=lambda g_: g_.length)
    if oc.is_empty or oc.length < 1.0: return None
    c = np.asarray(oc.coords)
    if np.linalg.norm(c[0] - (Q[0] + dd * n_[0])) > np.linalg.norm(c[-1] - (Q[0] + dd * n_[0])): oc = _LS(c[::-1])
    pr = np.maximum.accumulate([oc.project(_Pt(*(Q[i] + dd * n_[i]))) for i in idx]); pr[0], pr[-1] = 0.0, oc.length
    out = []
    for j in range(len(idx) - 1):
        if pr[j + 1] - pr[j] < 0.2: pr[j + 1] = min(pr[j] + 0.2, oc.length)
        g_ = _sub(oc, pr[j], pr[j + 1]); cc = np.asarray(g_.coords) if g_.geom_type == "LineString" else np.asarray([g_.coords[0]] * 2)
        out.append(cc[:, :2])
    for j in range(len(out) - 1): out[j + 1][0] = out[j][-1]          # 끝점 정확히 공유
    return out
def clean(P, tol=0.05):
    """연속해서 tol 보다 가까운 점 제거 (첫·끝점은 유지: 이웃 차선과 공유하는 노드)"""
    keep = [0]
    for i_ in range(1, len(P) - 1):
        if np.linalg.norm(P[i_] - P[keep[-1]]) >= tol: keep.append(i_)
    if len(keep) > 1 and np.linalg.norm(P[-1] - P[keep[-1]]) < tol: keep.pop()
    return P[keep + [len(P) - 1]]
def dedup(ids): return [x for i_, x in enumerate(ids) if i_ == 0 or x != ids[i_ - 1]]
lanes = []; ei = 0
for e in list(G.edges(keys=True)):
    u, v, _ = e; P = G.edges[e]["pts"]; u0_ = G.edges[e]["u"]; v0_ = v if u0_ == u else u
    if not np.allclose(P[0], G.nodes[u0_]["xy"]): P = P[::-1]
    Ltot = arclen(P)[-1]; ow = G.edges[e].get("oneway", False); nm = G.edges[e].get("name", f"aisle{ei}"); ei += 1
    tr = lambda n: (0.0 if str(n).startswith("T_") else min(a.dead_trim, 0.3 * Ltot)) if G.degree(n) == 1 else min(a.trim, 0.35 * Ltot)   # 막다른 끝: 골격이 모서리로 휘어 들어가는 부분 제거
    s0, s1 = tr(u0_), Ltot - tr(v0_)
    if s1 - s0 < 2.0: continue
    C = cut(P, s0, s1); zf = zfun(e)
    dead = lambda n: G.degree(n) == 1 and not str(n).startswith("T_")
    dirs = [(C, u0_, v0_, "f")] if ow else [d_ for d_ in [(C, u0_, v0_, "f"), (C[::-1], v0_, u0_, "b")] if not dead(d_[1])]   # 막다른 통로: 들어가는 방향만
    for Q, na, nb, dn in dirs:
        n_ = nrm(Q)
        d = arclen(Q); k = max(1, int(np.ceil(d[-1] / a.seg_len))); br = np.linspace(0, d[-1], k + 1)
        idx = [int(np.argmin(np.abs(d - b))) for b in br]; idx[0], idx[-1] = 0, len(Q) - 1
        idx = sorted(set(idx))
        PL = bound_pieces(Q, n_, a.lane_w / 2 if ow else 0.0, idx); PR = bound_pieces(Q, n_, -(a.lane_w / 2 if ow else W2), idx)
        if PL is None or PR is None: print("  차선 경계 생성 실패", nm, dn); continue
        prev = None; first = None
        for j in range(len(idx) - 1):
            Lp, Rp = clean(PL[j]), clean(PR[j]); zL, zR = zf(Lp), zf(Rp)
            lid = dedup([N(*Lp[t], zL[t]) for t in range(len(Lp))]); rid = dedup([N(*Rp[t], zR[t]) for t in range(len(Rp))])
            if len(lid) < 2 or len(rid) < 2: print("  퇴화 차선 건너뜀", nm, dn, j); continue
            name = f"{nm}_{j}" if ow else f"{nm}{dn}_{j}"
            osm.rel([(osm.way(lid, LINE), "left"), (osm.way(rid, LINE), "right")], TAG(name)); lanes.append(name)
            if first is None: first = (name, lid[0], rid[0], Lp[0], Rp[0], Q[min(idx[j] + 2, len(Q) - 1)] - Q[idx[j]])
            prev = (name, lid[-1], rid[-1], Lp[-1], Rp[-1], Q[idx[j + 1]] - Q[max(idx[j + 1] - 2, 0)])
        if first is None: continue
        ports_out.setdefault(na, []).append(first + (e,)); ports_in.setdefault(nb, []).append(prev + (e,))
# 교차점 연결 차선 (베지어)
def bez(A, tA, B, tB, n=10):
    L = np.linalg.norm(B - A); tA = tA / max(np.linalg.norm(tA), 1e-9); tB = tB / max(np.linalg.norm(tB), 1e-9)
    c1, c2 = A + tA * L / 3, B - tB * L / 3; t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 3 * A + 3 * (1 - t) ** 2 * t * c1 + 3 * (1 - t) * t ** 2 * c2 + t ** 3 * B
nconn = 0
for J in G.nodes:
    for (ni, Li, Ri, Lxi, Rxi, ti, ei_) in ports_in.get(J, []):
        for (no, Lo, Ro, Lxo, Rxo, to, eo_) in ports_out.get(J, []):
            if eo_ == ei_: continue                                  # U턴 없음 (공유 중심선 때문에 U턴 차선의 왼쪽 경계가 한 점으로 퇴화 → mission planner segfault)
            ang = np.degrees(np.arccos(np.clip(np.dot(ti, to) / (np.linalg.norm(ti) * np.linalg.norm(to) + 1e-9), -1, 1)))
            if ang > a.max_turn: continue
            BL, BR = bez(Lxi, ti, Lxo, to), bez(Rxi, ti, Rxo, to)
            # 회전 구간 여유: 두 경계를 중간에서 바깥으로 conn_bulge·sin(πt) 만큼 벌림 (끝점은 이웃 차선과 공유하므로 고정)
            Cm = (BL + BR) / 2; wv = BL - BR; wv /= np.maximum(np.linalg.norm(wv, axis=1, keepdims=True), 1e-9); sb = a.conn_bulge * np.sin(np.linspace(0, np.pi, len(BL)))[:, None]
            BL, BR = clean(BL + wv * sb), clean(BR - wv * sb)
            zl, zr = fz(BL[:, 0], BL[:, 1]), fz(BR[:, 0], BR[:, 1])
            lid = dedup([Li] + [N(*BL[t], zl[t]) for t in range(1, len(BL) - 1)] + [Lo]); rid = dedup([Ri] + [N(*BR[t], zr[t]) for t in range(1, len(BR) - 1)] + [Ro])
            if len(lid) < 2 or len(rid) < 2 or np.linalg.norm(Lxi - Lxo) < 0.3 or np.linalg.norm(Rxi - Rxo) < 0.3: continue
            osm.rel([(osm.way(lid, LINE), "left"), (osm.way(rid, LINE), "right")], TAG(f"conn_{J}_{nconn}")); lanes.append(f"conn_{J}_{nconn}"); nconn += 1
print(f"lanelet {len(lanes)} 개 (통로·진입·진출 {len(lanes) - nconn}, 교차 연결 {nconn})")
osm.write(f"{a.out}/lanelet2_map.osm")
open(f"{a.out}/map_projector_info.yaml", "w").write(f"projector_type: LocalCartesianUTM\nvertical_datum: WGS84\nmap_origin:\n  latitude: {a.lat0:.9f}\n  longitude: {a.lon0:.9f}\n  altitude: 0.0\n")

# 4) pointcloud_map.pcd (NDT 용: 천장·벽·기둥 포함, 바닥 0.6 m 아래 유령 층 제외)
las = laspy.read(a.las); X, Y, Z = np.asarray(las.x), np.asarray(las.y), np.asarray(las.z); I = np.asarray(las.intensity).astype(np.float32)
h = Z - floor_z(X, Y); m = (h > -0.6) & (h < 6.0)
X, Y, Z, I = X[m], Y[m], Z[m], I[m]
k = np.floor(np.c_[X, Y, Z] / a.voxel).astype(np.int64); _, u = np.unique(k, axis=0, return_index=True)
X, Y, Z, I = X[u], Y[u], Z[u], I[u]; ux, uy = t2u.transform(X, Y)
pts = np.c_[ux - ox, uy - oy, Z - a.z0, I / max(I.max(), 1) * 255].astype(np.float32)
with open(f"{a.out}/pointcloud_map.pcd", "wb") as f:
    f.write((f"VERSION 0.7\nFIELDS x y z intensity\nSIZE 4 4 4 4\nTYPE F F F F\nCOUNT 1 1 1 1\nWIDTH {len(pts)}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {len(pts)}\nDATA binary\n").encode()); f.write(pts.tobytes())
print(f"pointcloud_map {len(pts):,} 점 (voxel {a.voxel} m), z {pts[:, 2].min():.1f}..{pts[:, 2].max():.1f} (map)")
json.dump(dict(parking_lots=len(lots), lot_area_m2=float(sum(p.area for p in lots)), parking_spaces=n_sp, lanelets=lanes, pcd_points=int(len(pts))), open(f"{a.out}/build_info.json", "w"), indent=1)
