"""국민대 캠퍼스 도로 Lanelet2 지도(초안) 생성.

항공사진(kookmin_ortho_5186.tif, EPSG:5186)에서 눈으로 딴 도로 중심선(ROADS)을
양방향 2차로(차로폭 LANE_W) lanelet 으로 만들고, 교차로(JUNCTIONS)에서 만나는 도로끼리
연결 lanelet(좌/우회전·직진)을 만든다. Autoware 용 출력:
  lanelet2_map.osm, map_projector_info.yaml(LocalCartesianUTM), pointcloud_map.pcd(평지 더미)

    python3 make_lanelet2.py OUT_DIR [--roads roads.json] [--preview preview.png]

좌표는 EPSG:5186 에서 (x-199000, y-556000) 로 줄여 적는다. 고도는 0(평지 가정).
도로마다 정방향(점 순서대로) 차로 = "<이름>_fwd", 역방향 차로 = "<이름>_bwd" (우측통행).
"""
import math
import os
import sys

import numpy as np
from osgeo import osr

X_OFF, Y_OFF = 199000.0, 556000.0
LANE_W = 3.5               # 차로폭 [m] (기본값; roads.json 의 lane_w 로 도로별 지정 가능)
LANE_WS = {}               # 도로별 차로폭 (load_roads)
ELE = None                 # (x, y) → 노면 높이 [m] (--ground 로 bag 궤적 기반 설정, 없으면 0)
SPEED = 20                 # 캠퍼스 제한속도 [km/h]
TRIM = 11.0                # 교차로 중심에서 이 반경 안은 연결 lanelet 로 대체 (--junctions 없을 때)
JUNC = {}                  # --junctions: 교차로 이름 → CARLA xodr 연결 차로 목록 (tools/xodr_junctions.py)
XLANES = []                # --junctions: xodr 일반 도로 차로 중심선 (합쳐진 교차로의 연결로에 사용)
R_SHARP = 5.0              # xodr 연결 차로의 최소 회전반경이 이보다 작으면(예각 회전, netconvert 는 1.4 m 까지 만든다) 차가 못 돈다
R_TARGET = 6.5             # → 도로를 더 잘라내고 이 반경 이상의 베지어로 잇는다 (CARLA 교차로 내부·도로 끝은 모두 포장면)
EXTRA = {}                 # (도로, 끝 0/1) → 추가 트림 [m]
STUB = {}                  # (도로, 끝) → 추가로 잘라낸 도로 중심선 구간 (다른 연결로를 늘이는 데 씀)
SHARP = set()              # 합쳐진 교차로(xodr 교차로 없음)에서 베지어로 바꿀 (도로a, 끝a, 도로b, 끝b)
RS, XC = {}, {}            # 도로 → 재표본 중심선, (x0, x1) xodr 교차로 경계 호장
ORIGIN = (580.0, 918.0)    # map 원점 = 중앙 광장

JUNCTIONS = {
    "plaza": (580.0, 918.0),     # 중앙 광장: 정문 도로·도서관 방향·북악관 방향·안쪽 도로
    "north_j": (895.0, 937.0),   # 본관 뒤 작업도로가 북악산로에 붙는 곳
    "egate_j": (913.0, 784.0),   # 동문: 캠퍼스 동쪽 길이 북악산로에 붙는 곳
}

# 도로 중심선 (점 순서 = 정방향). 끝점이 교차로 중심이면 그 교차로에 연결된다.
# 확신도: A = 차량·차선이 보임, B = 포장 확인·차량 통행 추정, C = 나무에 가려 추정 → 현장 확인 필요
ROADS = {
    # --- 정문 쪽 (서쪽 묶음) ---
    "gate": [(530, 818), (538, 840), (547, 860), (558, 880), (569, 900), (580, 918)],              # A 정문(정릉로) → 광장
    "library": [(476, 993), (495, 978), (515, 963), (540, 945), (560, 930), (580, 918)],           # A 성곡도서관·공학관 → 광장
    "bukak": [(697, 978), (680, 962), (665, 945), (653, 931), (635, 925), (605, 922), (580, 918)],  # A 북악관 → 광장
    "inner": [(580, 918), (600, 906), (630, 904), (660, 900), (700, 888), (735, 874)],            # B 광장 → 학생회관 앞 (막다른 길)
    # --- 동쪽 묶음 (북악산로로 연결) ---
    "north_svc": [(775, 1003), (790, 995), (804, 980), (820, 964), (840, 946), (856, 934),
                  (872, 930), (895, 937)],                                                       # B 본관 뒤 작업장 → 북악산로
    "bukakro": [(895, 937), (920, 937), (946, 936), (960, 933), (971, 919), (980, 900), (987, 875),
                (989, 862), (985, 852), (976, 846), (960, 842), (944, 836), (932, 828), (924, 816),
                (918, 800), (913, 784)],                                                         # A 북악산로(공공도로) 동쪽 고리
    "bukakro_s": [(913, 784), (913, 770), (913, 755), (914, 740)],                                # A 북악산로 남쪽으로 (지도 끝)
    "east": [(913, 784), (890, 787), (874, 789), (863, 781), (853, 770), (848, 750), (850, 730),
             (853, 720), (847, 705), (835, 688)],                                                # B/C 동문 → 체육관 남쪽 → 남쪽 건물군
}

src = osr.SpatialReference(); src.ImportFromEPSG(5186)
wgs = osr.SpatialReference(); wgs.ImportFromEPSG(4326)
wgs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
src.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
TO_LL = osr.CoordinateTransformation(src, wgs)


def resample(pts, step=2.0):
    """폴리라인을 step 간격으로 재표본."""
    pts = np.asarray(pts, float)
    seg = np.hypot(*np.diff(pts, axis=0).T)
    s = np.r_[0, np.cumsum(seg)]
    n = max(2, int(round(s[-1] / step)) + 1)
    t = np.linspace(0, s[-1], n)
    return np.c_[np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])]


def junction_at(p):
    """점 p 가 교차로 중심이면 그 이름."""
    for k, c in JUNCTIONS.items():
        if math.hypot(p[0] - c[0], p[1] - c[1]) < 1.0:
            return k
    return None


def trim(pts, j0, j1, r):
    """교차로에 붙은 끝에서 반경 r 안의 점을 잘라낸다."""
    keep = np.ones(len(pts), bool)
    for j in (j0, j1):
        if j:
            c = JUNCTIONS[j]
            keep &= np.hypot(pts[:, 0] - c[0], pts[:, 1] - c[1]) >= r
    idx = np.flatnonzero(keep)
    return pts[idx[0]: idx[-1] + 1]


def offset(pts, dist):
    """진행 방향 오른쪽(+)으로 dist 만큼 평행 이동."""
    d = np.gradient(pts, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    right = np.c_[d[:, 1], -d[:, 0]]
    return pts + right * dist


def arc(pts):
    """누적 호장."""
    return np.r_[0, np.cumsum(np.hypot(*np.diff(np.asarray(pts, float), axis=0).T))]


def point_at(pts, s):
    a = arc(pts)
    return np.array([np.interp(s, a, pts[:, 0]), np.interp(s, a, pts[:, 1])])


def cut(pts, s0, s1):
    """호장 s0..s1 구간만 남기고 양 끝을 보간점으로 맞춘다."""
    a = arc(pts)
    inner = pts[(a > s0 + 0.5) & (a < s1 - 0.5)]
    return np.vstack([point_at(pts, s0), inner, point_at(pts, s1)])


def proj_s(pts, p):
    """점 p 에 가장 가까운 폴리라인 위치의 호장과 거리."""
    a = arc(pts); best = (1e9, 0.0)
    for i in range(len(pts) - 1):
        d = pts[i + 1] - pts[i]; L2 = float(d @ d)
        t = 0.0 if L2 == 0 else max(0.0, min(1.0, float((p - pts[i]) @ d) / L2))
        q = pts[i] + t * d; dist = float(np.hypot(*(p - q)))
        if dist < best[0]:
            best = (dist, a[i] + t * math.sqrt(L2))
    return best[1], best[0]


def load_junctions(path):
    """xodr_junctions.py 출력(map 프레임 = UTM52 − 광장 원점)을 축소 5186 좌표로 바꿔 JUNC 에 담는다.
    교차로 이름은 make_carla_xodr.write_osm 과 같은 규칙(1000 + JUNCTIONS 순번)."""
    import json
    global JUNC
    utm = osr.SpatialReference(); utm.ImportFromEPSG(32652); utm.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    to_utm = osr.CoordinateTransformation(wgs, utm); from_utm = osr.CoordinateTransformation(utm, src)
    lon0, lat0, _ = TO_LL.TransformPoint(ORIGIN[0] + X_OFF, ORIGIN[1] + Y_OFF)
    ox, oy, _ = to_utm.TransformPoint(lon0, lat0)
    names = {str(1000 + i): j for i, j in enumerate(JUNCTIONS)}
    global XLANES
    JUNC = {j: [] for j in JUNCTIONS}
    d = json.load(open(path))
    conv = lambda P: np.array([[*from_utm.TransformPoint(x + ox, y + oy)[:2]] for x, y in P]) - (X_OFF, Y_OFF)
    XLANES = [conv(l["pts"]) for l in d.get("lanes", [])]
    for c in d["connections"]:
        pts = np.array([[*from_utm.TransformPoint(x + ox, y + oy)[:2]] for x, y in c["pts"]]) - (X_OFF, Y_OFF)
        j = names.get(c["junction"])
        if j is None or math.hypot(*(pts.mean(axis=0) - JUNCTIONS[j])) > 40:
            print(f"  경고: 연결 {c['src']}->{c['dst']} ({c['junction']}) 교차로 매칭 실패"); continue
        JUNC[j].append(dict(src=c["src"], dst=c["dst"], pts=pts))
    print(f"교차로 연결(xodr) {sum(len(v) for v in JUNC.values())} 개 로드")


def clean_offset(center, poly, min_seg=0.3):
    """오프셋 폴리라인의 접힘(안쪽 경계의 곡률반경 < 오프셋) 제거: 중심선 진행방향과 반대로 가는 점과 너무 가까운 점을 버린다.
    접힌 경계는 lanelet2 가 방향이 뒤집혔다고 보고 경계를 뒤집어 연결(successor)이 끊긴다."""
    center = np.asarray(center, float); poly = np.asarray(poly, float)
    d = np.gradient(center, axis=0); d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    keep = [0]
    for i in range(1, len(poly) - 1):
        v = poly[i] - poly[keep[-1]]
        ahead_of_end = float((poly[-1] - poly[i]) @ d[i]) > min_seg   # 끝점보다 앞서 나간 점(끝에서 되돌아옴)도 버린다
        if float(v @ d[i]) > 0 and np.linalg.norm(v) >= min_seg and ahead_of_end:
            keep.append(i)
    keep.append(len(poly) - 1)
    return poly[keep]


def xodr_lane_between(pa, pb):
    """xodr 차로 중심선 중 pa, pb 둘 다 1.2 m 안에서 지나는 것의 pa..pb 구간 (없으면 None)."""
    best = None
    for L in XLANES:
        sa, da = proj_s(L, pa); sb, db = proj_s(L, pb)
        if da < 1.2 and db < 1.2 and sb > sa + 1.0 and (best is None or da + db < best[0]):
            best = (da + db, cut(L, sa, sb))
    return None if best is None else best[1]


def bezier(p0, h0, p1, h1, n=14):
    """p0 에서 방향 h0 로 출발해 p1 에 방향 h1 로 도착하는 3차 베지어 (교차로 회전 경로)."""
    k = 0.4 * np.linalg.norm(p1 - p0)
    c0, c1 = p0 + h0 * k, p1 - h1 * k
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * c0 + 3 * (1 - t) * t ** 2 * c1 + t ** 3 * p1


def min_radius(P, step=1.5):
    """폴리라인의 최소 회전반경 (등간격 재표본 후 3점 외접원)."""
    P = np.asarray(P, float); a = arc(P)
    if a[-1] < 2 * step: return 1e9
    t = np.arange(0, a[-1], step); Q = np.c_[np.interp(t, a, P[:, 0]), np.interp(t, a, P[:, 1])]
    best = 1e9
    for i in range(1, len(Q) - 1):
        x, y, z = Q[i - 1], Q[i], Q[i + 1]; ab, bc, ca = np.linalg.norm(y - x), np.linalg.norm(z - y), np.linalg.norm(x - z)
        sp = (ab + bc + ca) / 2; area = max(sp * (sp - ab) * (sp - bc) * (sp - ca), 1e-12) ** 0.5
        best = min(best, ab * bc * ca / (4 * area))
    return best


def xodr_cut(name, c, j0, j1):
    """도로 중심선을 xodr 교차로 경계(연결 차로의 시작/끝)에서 자를 호장 (x0, x1)."""
    total = arc(c)[-1]; s0, s1 = 0.0, total; lw = LANE_WS.get(name, LANE_W)
    for end, j in ((0, j0), (1, j1)):
        if not j:
            continue
        if not JUNC[j]:   # netconvert 가 2-도로 교차로를 합쳐 xodr 에 없는 교차로: 6 m 씩 잘라 베지어로 잇는다
            if end == 0: s0 = 6.0
            else: s1 = total - 6.0
            continue
        ss = []           # 이름이 아니라 형상으로: 연결 차로의 시작/끝점이 이 도로의 차로 중심(폭/2) 위에 있으면
        for con in JUNC[j]:
            for P in (con["pts"][0], con["pts"][-1]):
                sp, d = proj_s(c, P)
                if abs(d - lw / 2) < lw * 0.3 and (sp < total / 2) == (end == 0) and abs(sp - (0 if end == 0 else total)) < 40:
                    ss.append(sp)
        if ss:
            if end == 0: s0 = float(np.mean(ss))
            else: s1 = float(np.mean(ss))
        else:
            print(f"  경고: {name} 의 {j} 쪽 교차로 경계를 못 찾음 → TRIM {TRIM} m")
            if end == 0: s0 = TRIM
            else: s1 = total - TRIM
    return s0, s1


def road_end_at(P):
    """점 P(차로 중심 위)가 놓인 (도로, 끝 0/1)."""
    for name, c in RS.items():
        lw = LANE_WS.get(name, LANE_W); sp, d = proj_s(c, P); total = arc(c)[-1]
        if abs(d - lw / 2) < lw * 0.3:
            if sp < 40: return (name, 0)
            if total - sp < 40: return (name, 1)
    return None


def lane_end(name, end, extra, arrive):
    """도로 끝을 extra 만큼 더 잘랐을 때의 차로 중심 끝점과 진행 방향 (arrive: 교차로로 들어오는 차로)."""
    c = RS[name]; lw = LANE_WS.get(name, LANE_W); x0, x1 = XC[name]
    s = x0 + extra if end == 0 else x1 - extra
    tan = point_at(c, s + 0.5) - point_at(c, s - 0.5); tan /= np.linalg.norm(tan)
    fwd = (end == 1) == arrive          # 끝(1)에 도착·시작(0)에서 출발 = 정방향 차로
    p = point_at(c, s) + np.array([tan[1], -tan[0]]) * (lw / 2 if fwd else -lw / 2)   # 오른쪽 법선 (offset 과 같은 부호)
    return p, (tan if fwd else -tan)


def plan_extra(ea, eb):
    """두 도로 끝 사이 베지어가 R_TARGET 이상이 되는 최소 추가 트림 (반경, 트림)."""
    cap = min((XC[ea[0]][1] - XC[ea[0]][0]) / 3, (XC[eb[0]][1] - XC[eb[0]][0]) / 3)
    cands = []
    for e in (2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0):
        if e > cap: break
        pa, ha = lane_end(*ea, e, True); pb, hb = lane_end(*eb, e, False)
        cands.append((min_radius(bezier(pa, ha, pb, hb, 40), 1.0), e))
    ok = [c_ for c_ in cands if c_[0] >= R_TARGET]
    return (min(ok, key=lambda c_: c_[1]) if ok else max(cands)) + (cands,)


def plan_sharp():
    """최소 반경 < R_SHARP 인 연결로: 양쪽 도로를 더 잘라 R_TARGET 이상의 베지어로 바꾼다 (EXTRA 결정)."""
    for j in JUNCTIONS:
        if not JUNC.get(j):   # 합쳐진 교차로: 도착×출발 쌍마다 xodr 차로 중심(합쳐진 도로의 급한 굴곡)을 검사
            ends = [(n, 0) for n, raw in ROADS.items() if junction_at(raw[0]) == j] + [(n, 1) for n, raw in ROADS.items() if junction_at(raw[-1]) == j]
            for ea in ends:
                for eb in ends:
                    if ea[0] == eb[0]: continue
                    centre = xodr_lane_between(lane_end(*ea, 0.0, True)[0], lane_end(*eb, 0.0, False)[0]) if XLANES else None
                    r = min_radius(centre) if centre is not None else 1e9
                    if r >= R_SHARP: continue
                    rb, e, cands = plan_extra(ea, eb)
                    if rb <= r:
                        print(f"  예각 연결 {ea[0]}->{eb[0]}@{j}: xodr R {r:.1f} m, 베지어로 개선 안 됨 → xodr 유지"); continue
                    SHARP.add((ea[0], ea[1], eb[0], eb[1]))
                    print(f"  예각 연결 {ea[0]}->{eb[0]}@{j}(합쳐진 교차로): xodr R {r:.1f} m → 도로를 {e:.0f} m 더 잘라 베지어 R {rb:.1f} m")
                    EXTRA[ea] = max(EXTRA.get(ea, 0), e); EXTRA[eb] = max(EXTRA.get(eb, 0), e)
            continue
        for con in JUNC.get(j, []):
            r = min_radius(con["pts"])
            if r >= R_SHARP: continue
            ea, eb = road_end_at(con["pts"][0]), road_end_at(con["pts"][-1])
            if not ea or not eb or ea[0] == eb[0]: continue
            rb, e, cands = plan_extra(ea, eb)
            if rb <= r:
                print(f"  예각 연결 {con['src']}->{con['dst']}@{j}: xodr R {r:.1f} m, 베지어로 개선 안 됨 {[(round(x), round(y)) for x, y in cands]} → xodr 유지"); continue
            con["sharp"] = True
            print(f"  예각 연결 {con['src']}->{con['dst']}@{j}: xodr R {r:.1f} m → 도로 {ea[0]}/{eb[0]} 를 {e:.0f} m 더 잘라 베지어 R {rb:.1f} m")
            EXTRA[ea] = max(EXTRA.get(ea, 0), e); EXTRA[eb] = max(EXTRA.get(eb, 0), e)


class Osm:
    def __init__(self):
        self.nodes, self.ways, self.rels = [], [], []
        self.nid = 0

    def node(self, xy):
        self.nid += 1
        self.nodes.append((self.nid, xy))
        return self.nid

    def way(self, ids, tags):
        self.nid += 1
        self.ways.append((self.nid, ids, tags))
        return self.nid

    def rel(self, members, tags):
        self.nid += 1
        self.rels.append((self.nid, members, tags))
        return self.nid

    def write(self, path):
        L = ['<?xml version="1.0" encoding="UTF-8"?>', '<osm version="0.6" generator="kookmin make_lanelet2.py">',
             '  <MetaInfo format_version="1" map_version="1"/>']
        for i, (x, y) in self.nodes:
            lon, lat, _ = TO_LL.TransformPoint(x + X_OFF, y + Y_OFF)
            ele = ELE(x, y) if ELE else 0.0
            L.append(f'  <node id="{i}" lat="{lat:.9f}" lon="{lon:.9f}"><tag k="ele" v="{ele:.2f}"/></node>')
        for i, ids, tags in self.ways:
            L.append(f'  <way id="{i}">' + "".join(f'<nd ref="{n}"/>' for n in ids)
                     + "".join(f'<tag k="{k}" v="{v}"/>' for k, v in tags.items()) + "</way>")
        for i, mem, tags in self.rels:
            L.append(f'  <relation id="{i}">' + "".join(f'<member type="way" ref="{r}" role="{ro}"/>' for r, ro in mem)
                     + "".join(f'<tag k="{k}" v="{v}"/>' for k, v in tags.items()) + "</relation>")
        L.append("</osm>")
        open(path, "w").write("\n".join(L) + "\n")


LANELET_TAGS = dict(type="lanelet", subtype="road", location="urban", one_way="yes",
                    speed_limit=str(SPEED), **{"participant:vehicle": "yes"})


def load_roads(path):
    """roads_from_lines.py 가 만든 도로망 JSON 으로 ROADS·JUNCTIONS 교체 (QGIS 에서 그린 선 기반)."""
    import json
    global ROADS, JUNCTIONS, LANE_WS
    d = json.load(open(path))
    LANE_WS = {k: float(v) for k, v in d.get("lane_w", {}).items()}
    JUNCTIONS = {k: tuple(v) for k, v in d["junctions"].items()}
    ROADS = {k: cut_self_overlap([tuple(p) for p in v]) for k, v in d["roads"].items()}


def cut_self_overlap(pts, gap=2 * LANE_W + 3.0, skip=25.0):
    """도로가 자기 자신 쪽으로 되돌아오면(회차 고리 등) 겹치기 직전에서 끊는다.
    lanelet2 는 왼/오른 경계 방향을 끝점 거리로 추정해 뒤집기 때문에, 시작과 끝이 가까운 고리는 깨진다."""
    p = resample(pts, 1.0)
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    for k in range(len(p)):
        prev = np.flatnonzero(s < s[k] - skip)
        if len(prev) and np.hypot(*(p[prev] - p[k]).T).min() < gap:
            print(f"  고리 감지: {s[k]:.0f} m 지점에서 끊음 (전체 {s[-1]:.0f} m)")
            return [tuple(q) for q in p[: max(k - 2, 2)][::2]] + [tuple(p[max(k - 2, 2)])]
    return pts


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    if "--roads" in sys.argv:
        load_roads(sys.argv[sys.argv.index("--roads") + 1])
    if "--ground" in sys.argv:      # bag 궤적 노면(preprocess.py ground_traj.npy)과 z0.txt 가 있는 폴더
        set_ground(sys.argv[sys.argv.index("--ground") + 1])
    if "--junctions" in sys.argv:   # CARLA xodr 교차로 연결 차로(tools/xodr_junctions.py) → 연결 lanelet·도로 트림
        load_junctions(sys.argv[sys.argv.index("--junctions") + 1])
    osm = Osm()
    for name, raw in ROADS.items():
        RS[name] = resample(raw)
        if JUNC: XC[name] = xodr_cut(name, RS[name], junction_at(raw[0]), junction_at(raw[-1]))
    if JUNC: plan_sharp()
    arrive = {j: [] for j in JUNCTIONS}   # 교차로로 들어오는 차로 끝: (도로, 중심선 노드, 우측 노드, 방향)
    depart = {j: [] for j in JUNCTIONS}   # 교차로에서 나가는 차로 시작
    polys = []                            # 미리보기용 (좌표, 종류)
    for name, raw in ROADS.items():
        j0, j1 = junction_at(raw[0]), junction_at(raw[-1])
        lw = LANE_WS.get(name, LANE_W)
        c = RS[name]
        if JUNC:   # 도로를 xodr 교차로 경계(연결 차로의 시작/끝)에서 자른다 (+ 예각 연결로의 추가 트림)
            x0, x1 = XC[name]; e0, e1 = EXTRA.get((name, 0), 0.0), EXTRA.get((name, 1), 0.0)
            s0, s1 = x0 + e0, x1 - e1
            if e0: STUB[(name, 0)] = cut(c, x0, s0)   # 교차로 쪽(x0) → 새 도로 시작(s0)
            if e1: STUB[(name, 1)] = cut(c, s1, x1)   # 새 도로 끝(s1) → 교차로 쪽(x1)
            c = cut(c, s0, s1)
        else:
            c = trim(c, j0, j1, TRIM)
        rr = offset(c, lw)                # 정방향 차로의 오른쪽 경계
        rl = offset(c, -lw)               # 역방향 차로의 오른쪽 경계(정방향 기준 왼쪽)
        cid = [osm.node(p) for p in c]
        rid = [osm.node(p) for p in rr]
        lid = [osm.node(p) for p in rl]
        # 정방향 lanelet: 왼쪽 = 중심선, 오른쪽 = rr
        w_c = osm.way(cid, dict(type="line_thin", subtype="solid", color="yellow"))
        w_r = osm.way(rid, dict(type="road_border"))
        osm.rel([(w_c, "left"), (w_r, "right")], dict(LANELET_TAGS, name=f"{name}_fwd"))
        # 역방향 lanelet: 왼쪽 = 중심선(역순), 오른쪽 = rl(역순). 노드 공유
        w_cr = osm.way(cid[::-1], dict(type="line_thin", subtype="solid", color="yellow"))
        w_l = osm.way(lid[::-1], dict(type="road_border"))
        osm.rel([(w_cr, "left"), (w_l, "right")], dict(LANELET_TAGS, name=f"{name}_bwd"))
        h_end = (c[-1] - c[-2]) / np.linalg.norm(c[-1] - c[-2])
        h_start = (c[1] - c[0]) / np.linalg.norm(c[1] - c[0])
        if j1:   # 끝이 교차로: 정방향이 도착, 역방향이 출발
            arrive[j1].append((name, (cid[-1], c[-1]), (rid[-1], rr[-1]), h_end, 1, lane_end(name, 1, 0.0, True)[0] if JUNC else c[-1]))
            depart[j1].append((name, (cid[-1], c[-1]), (lid[-1], rl[-1]), -h_end, 1, lane_end(name, 1, 0.0, False)[0] if JUNC else c[-1]))
        if j0:   # 시작이 교차로: 역방향이 도착, 정방향이 출발
            arrive[j0].append((name, (cid[0], c[0]), (lid[0], rl[0]), -h_start, 0, lane_end(name, 0, 0.0, True)[0] if JUNC else c[0]))
            depart[j0].append((name, (cid[0], c[0]), (rid[0], rr[0]), h_start, 0, lane_end(name, 0, 0.0, False)[0] if JUNC else c[0]))
        polys += [(c, "center"), (rr, "border"), (rl, "border")]
    # 교차로 연결 lanelet (xodr): CARLA 연결 차로 중심선을 그대로 써서 CARLA 도로와 일치시킨다
    for j in (JUNCTIONS if JUNC else []):
        for con in JUNC[j]:
            pts = con["pts"]
            # 도로 이름은 netconvert 가 바꿀 수 있어(2-도로 교차로 병합) 끝점 거리로 짝을 찾는다
            A = min(arrive[j], key=lambda e: np.hypot(*(e[5] - pts[0]))); B = min(depart[j], key=lambda e: np.hypot(*(e[5] - pts[-1])))
            a, ca, ra, h_in, ea, pxa = A; b, cb, rb, h_out, eb, pxb = B
            da = np.hypot(*(pxa - pts[0])); db = np.hypot(*(pxb - pts[-1]))
            if da > 4.0 or db > 4.0:
                print(f"  경고: 연결 {con['src']}->{con['dst']}@{j} 끝점이 도로 끝과 {da:.1f}/{db:.1f} m 떨어짐 → 건너뜀"); continue
            if a == b:   # 같은 도로로 되돌아가는 유턴 연결은 만들지 않는다
                continue
            if con.get("sharp"):   # 예각 회전: 더 잘라낸 도로 끝 사이를 베지어로
                pts = bezier((ca[1] + ra[1]) / 2, h_in, (cb[1] + rb[1]) / 2, h_out, 24)
            else:                  # 추가로 잘린 도로 끝이 있으면 그 구간의 차로 중심으로 연결로를 늘인다
                pre, post = STUB.get((a, ea)), STUB.get((b, eb))
                if pre is not None:
                    lane = offset(pre, LANE_WS.get(a, LANE_W) / 2 * (1 if ea == 1 else -1))
                    pts = np.vstack([lane[::-1] if ea == 0 else lane, pts])
                if post is not None:
                    lane = offset(post, LANE_WS.get(b, LANE_W) / 2 * (1 if eb == 0 else -1))
                    pts = np.vstack([pts, lane[::-1] if eb == 1 else lane])
            w = (LANE_WS.get(a, LANE_W) + LANE_WS.get(b, LANE_W)) / 2
            cross = h_in[0] * h_out[1] - h_in[1] * h_out[0]
            ang = math.degrees(math.asin(max(-1, min(1, cross))))
            turn = "straight" if abs(ang) < 30 else ("left" if ang > 0 else "right")
            bounds = {}
            for side, dist, (na, pa), (nb, pb) in (("left", -w / 2, ca, cb), ("right", w / 2, ra, rb)):
                poly = clean_offset(pts, offset(pts, dist))
                keep = (np.hypot(*(poly - pa).T) > 0.6) & (np.hypot(*(poly - pb).T) > 0.6)
                mid = [osm.node(q) for q in poly[keep]]
                bounds[side] = osm.way([na] + mid + [nb], dict(type="virtual"))
                polys.append((np.vstack([pa, poly[keep], pb]), "virtual"))
            osm.rel([(bounds["left"], "left"), (bounds["right"], "right")],
                    dict(LANELET_TAGS, turn_direction=turn, name=f"{a}->{b}@{j}"))
    # 교차로 연결 lanelet (베지어): 도착 차로 끝 → (다른 도로의) 출발 차로 시작
    for j in [j for j in JUNCTIONS if not (JUNC and JUNC[j])]:   # xodr 연결이 없는 교차로만 베지어
        for a, ca, ra, h_in, ea, _ in arrive[j]:
            for b, cb, rb, h_out, eb, _ in depart[j]:
                if a == b or float(np.dot(h_in, h_out)) < -0.7:   # 같은 도로·유턴(135° 이상)은 연결 안 함
                    continue
                cross = h_in[0] * h_out[1] - h_in[1] * h_out[0]
                ang = math.degrees(math.asin(max(-1, min(1, cross))))
                turn = "straight" if abs(ang) < 30 else ("left" if ang > 0 else "right")
                bounds = {}
                centre = xodr_lane_between((ca[1] + ra[1]) / 2, (cb[1] + rb[1]) / 2) if XLANES and (a, ea, b, eb) not in SHARP else None
                if centre is None:
                    centre = bezier((ca[1] + ra[1]) / 2, h_in, (cb[1] + rb[1]) / 2, h_out)
                    curves = {"left": bezier(ca[1], h_in, cb[1], h_out), "right": bezier(ra[1], h_in, rb[1], h_out)}
                else:   # 합쳐진 교차로: CARLA 차로 중심선을 따라 경계를 만든다 (양 끝은 도로 경계 노드에 맞춤)
                    wj = (LANE_WS.get(a, LANE_W) + LANE_WS.get(b, LANE_W)) / 2
                    curves = {s_: np.vstack([p0, offset(centre, dd)[1:-1], p1]) for s_, dd, p0, p1 in
                              (("left", -wj / 2, ca[1], cb[1]), ("right", wj / 2, ra[1], rb[1]))}
                for side, (na, pa), (nb, pb) in (("left", ca, cb), ("right", ra, rb)):
                    curve = clean_offset(centre, curves[side])
                    mid = [osm.node(q) for q in curve[1:-1]]
                    bounds[side] = osm.way([na] + mid + [nb], dict(type="virtual"))
                    polys.append((curve, "virtual"))
                osm.rel([(bounds["left"], "left"), (bounds["right"], "right")],
                        dict(LANELET_TAGS, turn_direction=turn, name=f"{a}->{b}@{j}"))
    osm.write(os.path.join(out, "lanelet2_map.osm"))
    # 원점: 중앙 광장 (위경도)
    lon0, lat0, _ = TO_LL.TransformPoint(ORIGIN[0] + X_OFF, ORIGIN[1] + Y_OFF)
    open(os.path.join(out, "map_projector_info.yaml"), "w").write(
        f"projector_type: LocalCartesianUTM\nvertical_datum: WGS84\nmap_origin:\n"
        f"  latitude: {lat0:.9f}\n  longitude: {lon0:.9f}\n  altitude: 0.0\n")
    if "--no-pcd" not in sys.argv:
        write_pcd(out, polys, lat0, lon0)
    print(f"nodes {len(osm.nodes)} ways {len(osm.ways)} lanelets {len(osm.rels)}  origin {lat0:.6f},{lon0:.6f}")
    if "--preview" in sys.argv:
        preview(polys, sys.argv[sys.argv.index("--preview") + 1])


def set_ground(d):
    """bag 궤적의 노면 높이로 ELE 설정: 가장 가까운 궤적점의 노면 타원체고 - z0(광장 노면)."""
    global ELE
    from scipy.spatial import cKDTree
    g = np.load(os.path.join(d, "ground_traj.npy"))
    z0 = float(open(os.path.join(d, "z0.txt")).read())
    tree = cKDTree(g[:, 1:3]); gz = g[:, 3] - z0
    ELE = lambda x, y: float(gz[tree.query((x, y))[1]])


def write_pcd(out, polys, lat0, lon0):
    """도로 주변 평지(z=0) 더미 점군 — map 프레임(LocalCartesianUTM 원점 기준, x 동 y 북)."""
    utm = osr.SpatialReference(); utm.ImportFromEPSG(32652)
    utm.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    to_utm = osr.CoordinateTransformation(src, utm)
    w2u = osr.CoordinateTransformation(wgs, utm)
    ox, oy, _ = w2u.TransformPoint(lon0, lat0)
    pts = np.vstack([p for p, _ in polys])
    x0, y0 = pts.min(0) - 10
    x1, y1 = pts.max(0) + 10
    g = np.mgrid[x0:x1:1.0, y0:y1:1.0].reshape(2, -1).T
    keep = np.zeros(len(g), bool)
    for p, _ in polys:
        for q in p:
            keep |= np.hypot(g[:, 0] - q[0], g[:, 1] - q[1]) < 12
    g = g[keep]
    xyz = []
    for x, y in g:
        ux, uy, _ = to_utm.TransformPoint(x + X_OFF, y + Y_OFF)
        xyz.append((ux - ox, uy - oy, 0.0))
    with open(os.path.join(out, "pointcloud_map.pcd"), "w") as f:
        f.write(f"VERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\nWIDTH {len(xyz)}\nHEIGHT 1\n"
                f"VIEWPOINT 0 0 0 1 0 0 0\nPOINTS {len(xyz)}\nDATA ascii\n")
        f.writelines(f"{x:.3f} {y:.3f} {z:.3f}\n" for x, y, z in xyz)


def preview(polys, path):
    """항공사진 위에 차선 경계를 그려 저장 (검수용)."""
    import subprocess
    from PIL import Image, ImageDraw
    x0, y0, x1, y1, r = 440, 660, 1005, 1015, 0.4
    tmp = path + ".base.png"
    subprocess.run(["gdal_translate", "-q", "-projwin", str(x0 + X_OFF), str(y1 + Y_OFF), str(x1 + X_OFF), str(y0 + Y_OFF),
                    "-tr", str(r), str(r), "-of", "PNG", "/home/user/sv/sonata/map/kookmin_ortho_5186.tif", tmp], check=True)
    im = Image.open(tmp).convert("RGB")
    d = ImageDraw.Draw(im)
    col = {"center": (255, 220, 0), "border": (255, 255, 255), "virtual": (0, 200, 255)}
    for p, k in polys:
        d.line([((x - x0) / r, (y1 - y) / r) for x, y in p], fill=col[k], width=3)
    im.save(path)
    os.remove(tmp)
    if os.path.exists(tmp + ".aux.xml"):
        os.remove(tmp + ".aux.xml")


if __name__ == "__main__":
    main()
