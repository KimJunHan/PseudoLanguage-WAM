"""r4 동쪽 고리(점군·bag 없음) 높이 보정: r4_fwd 중심선 (177.5, 81.0, 8.55) ~ (321.9, -69.7, -0.01) 사이를 호 길이 비례 직선으로.
원래 값은 8.6 → 10.1 m 평탄 → 2 m 만에 10 m 낙차(근거 없는 값)라 CARLA·psim 에서 절벽이 됨 (2026-11-27 사용자 승인).
r4_fwd 중심선에 투영해 [A, B] 사이·옆 6 m 안에 있는 모든 노드(r4_bwd·연결 lanelet 포함)의 ele 를 바꿈.
사용: python3 fix_r4_height.py MAP_DIR   (lanelet2_map.osm 을 고쳐 씀, 처음이면 lanelet2_map_pre_r4fix.osm 백업)"""
import sys, os, shutil, numpy as np, xml.etree.ElementTree as ET, lanelet2
from lanelet2.projection import UtmProjector
from lanelet2.io import Origin
D = sys.argv[1].rstrip("/") + "/"; f = D + "lanelet2_map.osm"
if not os.path.exists(D + "lanelet2_map_pre_r4fix.osm"): shutil.copy(f, D + "lanelet2_map_pre_r4fix.osm")
m = lanelet2.io.load(f, UtmProjector(Origin(37.611848630, 126.995243132)))
L = [l for l in m.laneletLayer if "name" in l.attributes and l.attributes["name"] == "r4_fwd"]
if not L: print("r4_fwd 없음, 건너뜀"); sys.exit(0)
C = np.array([[p.x, p.y, p.z] for p in L[0].centerline]); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C[:, :2], axis=0), axis=1))]
ia = int(np.argmin(np.hypot(C[:, 0] - 177.5, C[:, 1] - 81.0))); ib = int(np.argmin(np.hypot(C[:, 0] - 321.9, C[:, 1] + 69.7)))
sa, sb, za, zb = s[ia], s[ib], C[ia, 2], C[ib, 2]
# 촘촘한 중심선 (0.5 m)
u = np.arange(sa, sb, 0.5); Q = np.c_[np.interp(u, s, C[:, 0]), np.interp(u, s, C[:, 1])]
from scipy.spatial import cKDTree
T = cKDTree(Q)
T_ = ET.parse(f); R = T_.getroot(); n = 0; dzmax = 0
for nd in R.findall("node"):
    p = m.pointLayer[int(nd.get("id"))] if int(nd.get("id")) in m.pointLayer else None
    if p is None: continue
    d, i = T.query([p.x, p.y])
    if d > 6.0 or i == 0 or i == len(Q) - 1: continue
    z = za + (zb - za) * (u[i] - sa) / (sb - sa)
    for t in nd.findall("tag"):
        if t.get("k") == "ele": dzmax = max(dzmax, abs(float(t.get("v")) - z)); t.set("v", "%.3f" % z); n += 1
T_.write(f, encoding="utf-8", xml_declaration=True)
print(f"r4 보정: 중심선 {sa:.0f}~{sb:.0f} m ({sb - sa:.0f} m), {za:.2f} → {zb:.2f} ({abs(za - zb) / (sb - sa) * 100:.1f}%), 노드 {n} 개, 최대 변경 {dzmax:.2f} m")
