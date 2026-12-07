"""B3 를 교내가 아니라 B2 아래에 잇는다. B3 에서 교내로 바로 나가는 길은 없다 (첫 bag 의 교내↔B3 경사로 entry_*/exit_* 는 지움).
실제 구조(사용자): 교내 → B1 → B2 → B3, 나올 때 역순. 내려가는 경사로 위치는 층마다 같고, 올라오는 경사로 위치도 층마다 같다.
→ B1↔B2 경사로(새 bag) 평면 형상을 한 층 아래로 복사:
  - B2→B3 진입 = B2_entry_0 + B2_conn_J_entry_108 복사 (이름도 B2 처럼 B3_entry_0 + B3_conn_J_entry_c: 레이어 관리자는 *_entry_* 끝을 경사로 통과 목표로 씀 → 착지점(층 통로와 겹침) 앞에서 멈춤). 시작: B2_aisle20b_2 를 (B1 쪽 시작점과 같은 곳에서) 잘라 붙임, 끝: B3_conn_106_62 시작 노드
  - B3→B2 진출 = B2_exit_0 + B2_exit_1 복사. 시작: B3_conn_131_106 끝 노드(첫 10 m 에 걸쳐 붙임), 끝: B2 높이 (-7,-94)
    B1 은 여기서 교내 출구로 이어지지만 B2 는 bag 에 이 서쪽 구역이 없음 → B2 높이 회차로(B2_turn_*, 왼쪽 U 턴 R 5 m)로 B2_aisle21b_0 에 연결 (임시)
높이는 빌드에서 linear_ramps.py B3 가 ≥25 m 일정 경사로 다시 깐다 (B2 와 같은 방식). 평면 정합: B3 통로는 B2 와 중앙값 0.46 m 차이(정렬 불필요).
  python3 b3_under_b2.py MAP_DIR"""
import sys, re, numpy as np, xml.etree.ElementTree as ET, lanelet2
from lanelet2.projection import UtmProjector
from lanelet2.io import Origin
D = sys.argv[1].rstrip("/"); f = D + "/lanelet2_map.osm"
PJ = UtmProjector(Origin(37.611848630, 126.995243132))
T = ET.parse(f); R = T.getroot()
tag = lambda e, k: next((t.get("v") for t in e.findall("tag") if t.get("k") == k), None)
def settag(e, k, v):
    t = next((t for t in e.findall("tag") if t.get("k") == k), None)
    t.set("v", v) if t is not None else ET.SubElement(e, "tag", k=k, v=v)
N = {n.get("id"): n for n in R.findall("node")}; W = {w.get("id"): w for w in R.findall("way")}
nds = lambda w: [x.get("ref") for x in W[w].findall("nd")]
def xyz(i):
    n = N[i]
    if tag(n, "local_x") is None:
        p = PJ.forward(lanelet2.core.GPSPoint(float(n.get("lat")), float(n.get("lon")), 0.0)); return np.array([p.x, p.y, float(tag(n, "ele") or 0)])
    return np.array([float(tag(n, "local_x")), float(tag(n, "local_y")), float(tag(n, "ele") or 0)])
LL = {}
for r in R.findall("relation"):
    if tag(r, "type") != "lanelet": continue
    b = {m.get("role"): m.get("ref") for m in r.findall("member")}
    LL[tag(r, "name") or r.get("id")] = (r, b["left"], b["right"])
def ends(nm, at_end=True):
    _, l, rr = LL[nm]; k = -1 if at_end else 0; return nds(l)[k], nds(rr)[k]
mx = max(int(e.get("id")) for e in R if e.get("id")); nid = [mx + 10]
def node(p):
    nid[0] += 1; g = PJ.reverse(lanelet2.core.BasicPoint3d(p[0], p[1], p[2]))
    n = ET.Element("node", id=str(nid[0]), lat="%.9f" % g.lat, lon="%.9f" % g.lon)
    for k, v in (("local_x", "%.3f" % p[0]), ("local_y", "%.3f" % p[1]), ("ele", "%.3f" % p[2])): ET.SubElement(n, "tag", k=k, v=v)
    R.insert(0, n); N[n.get("id")] = n; return n.get("id")
def way(ids, floor="B3"):
    nid[0] += 1; w = ET.SubElement(R, "way", id=str(nid[0]))
    for i in ids: ET.SubElement(w, "nd", ref=i)
    for k, v in dict(type="line_thin", subtype="dashed", color="white", floor=floor).items(): ET.SubElement(w, "tag", k=k, v=v)
    W[w.get("id")] = w; return w.get("id")
def lanelet(name, left, right, floor="B3"):
    nid[0] += 1; r = ET.SubElement(R, "relation", id=str(nid[0]))
    wl, wr = way(left, floor), way(right, floor)
    ET.SubElement(r, "member", type="way", role="left", ref=wl); ET.SubElement(r, "member", type="way", role="right", ref=wr); LL[name] = (r, wl, wr)
    for k, v in dict(type="lanelet", subtype="road", location="urban", one_way="yes", speed_limit="10", name=name, floor=floor, **{"participant:vehicle": "yes"}).items():
        ET.SubElement(r, "tag", k=k, v=v)
def chain(names, C, z, s_nodes, e_nodes, split, floor="B3"):
    """중심선 C (n,2), 높이 z (n,) 로 lanelet 들. 처음·끝 경계는 기존 노드 (s_nodes, e_nodes = (좌,우)), split = 나눌 점 인덱스"""
    tg = np.gradient(C, axis=0); tg /= np.linalg.norm(tg, axis=1)[:, None]; nr = np.c_[-tg[:, 1], tg[:, 0]]
    w0 = np.linalg.norm(xyz(s_nodes[0])[:2] - xyz(s_nodes[1])[:2]); w1 = np.linalg.norm(xyz(e_nodes[0])[:2] - xyz(e_nodes[1])[:2])
    wd = np.linspace(w0, w1, len(C))
    Lft = [s_nodes[0]] + [node(np.r_[C[i] + nr[i] * wd[i] / 2, z[i]]) for i in range(1, len(C) - 1)] + [e_nodes[0]]
    Rgt = [s_nodes[1]] + [node(np.r_[C[i] - nr[i] * wd[i] / 2, z[i]]) for i in range(1, len(C) - 1)] + [e_nodes[1]]
    cuts = [0] + list(split) + [len(C) - 1]
    for nm, a_, b_ in zip(names, cuts[:-1], cuts[1:]): lanelet(nm, Lft[a_:b_ + 1], Rgt[a_:b_ + 1], floor)
def bez(P0, d0, P3, d3, k0, k3, n):
    t = np.linspace(0, 1, n)[:, None]; C1, C2 = P0 + d0 * k0, P3 - d3 * k3
    return (1 - t) ** 3 * P0 + 3 * (1 - t) ** 2 * t * C1 + 3 * (1 - t) * t ** 2 * C2 + t ** 3 * P3
unit = lambda h: np.array([np.cos(h), np.sin(h)])
mid = lambda pr: (xyz(pr[0]) + xyz(pr[1])) / 2
def setxyz(i, p):
    g = PJ.reverse(lanelet2.core.BasicPoint3d(p[0], p[1], p[2])); n = N[i]; n.set("lat", "%.9f" % g.lat); n.set("lon", "%.9f" % g.lon)
    settag(n, "local_x", "%.3f" % p[0]); settag(n, "local_y", "%.3f" % p[1]); settag(n, "ele", "%.3f" % p[2])
def split(name, pt):
    """lanelet name 을 pt 에서 둘로: 앞쪽은 새 relation(name_a), 원래 relation 은 뒤쪽. 각 경계에 투영점 노드를 넣고 새 way 로. 자른 (좌,우) 노드 반환"""
    r, l, rr = LL[name]; cut = {}; newb = {}
    for role, w in (("left", l), ("right", rr)):
        ids = nds(w); A = np.array([xyz(i) for i in ids]); best = None
        for k in range(len(A) - 1):
            v = A[k + 1, :2] - A[k, :2]; u = float(np.clip(np.dot(pt[:2] - A[k, :2], v) / max(v @ v, 1e-9), 0, 1)); q = A[k] + u * (A[k + 1] - A[k])
            d = np.linalg.norm(q[:2] - pt[:2])
            if best is None or d < best[0]: best = (d, k, q)
        _, k, q = best; c = node(q); cut[role] = c
        newb[role] = (way(ids[:k + 1] + [c], "B2"), way([c] + ids[k + 1:], "B2"))
    nid[0] += 1; ra = ET.SubElement(R, "relation", id=str(nid[0]))
    ET.SubElement(ra, "member", type="way", role="left", ref=newb["left"][0]); ET.SubElement(ra, "member", type="way", role="right", ref=newb["right"][0])
    for t in r.findall("tag"): ET.SubElement(ra, "tag", k=t.get("k"), v=t.get("v") if t.get("k") != "name" else name + "_a")
    for m in r.findall("member"):
        if m.get("role") in ("left", "right"): m.set("ref", newb[m.get("role")][1])
    LL[name + "_a"] = (ra, newb["left"][0], newb["right"][0]); LL[name] = (r, newb["left"][1], newb["right"][1])
    return cut["left"], cut["right"]
def copy_chain(src, dst, s_nodes, e_nodes, z0, z1, blend_start=0.0, floor="B3"):
    """src lanelet 들의 평면 경계를 복사해 dst 이름으로. 처음·끝 노드는 s_nodes/e_nodes(기존 노드, None 이면 새로). 높이는 z0→z1 호 길이 비례.
    blend_start>0: 시작 노드가 복사 원본 시작점과 다르면 그 차이를 처음 blend_start m 에 걸쳐 줄여가며 옮김"""
    new = {}; ends = {}
    for role_i, role in ((1, "left"), (2, "right")):
        seq = []
        for nm in src:
            ids = nds(LL[nm][role_i]); seq += ids if not seq else ids[1:]
        A = np.array([xyz(i) for i in seq]); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(A[:, :2], axis=0), axis=1))]
        d0 = (xyz(s_nodes[role_i - 1])[:2] - A[0, :2]) if s_nodes else np.zeros(2)
        for k, i in enumerate(seq):
            if k == 0 and s_nodes: new[i] = s_nodes[role_i - 1]; continue
            if k == len(seq) - 1 and e_nodes: new[i] = e_nodes[role_i - 1]; continue
            w = max(0.0, 1 - s[k] / blend_start) if blend_start > 0 else 0.0
            new[i] = node(np.r_[A[k, :2] + w * d0, z0 + (z1 - z0) * s[k] / s[-1]])
        ends[role] = new[seq[-1]]
    for nm, dn in zip(src, dst):
        lanelet(dn, [new[i] for i in nds(LL[nm][1])], [new[i] for i in nds(LL[nm][2])], floor)
    return ends["left"], ends["right"]
# 0) 첫 bag 교내↔B3 경사로 지우기
drop = [k for k in LL if re.match(r"^B3_(entry|exit)_\d+$", k)]
for k in drop:
    r, l, rr = LL.pop(k); R.remove(r)
    for w in (l, rr):
        if not any(m.get("ref") == w for rel in R.findall("relation") for m in rel.findall("member")): R.remove(W.pop(w))
print("지움:", sorted(drop))
zb2 = float(np.median([xyz(i)[2] for k in LL if k.startswith("B2_aisle") for w in LL[k][1:] for i in nds(w)]))
zb3 = float(np.median([xyz(i)[2] for k in LL if k.startswith("B3_aisle") for w in LL[k][1:] for i in nds(w)]))
# 1) B2→B3 진입: B2_entry_0 시작점(B1 위)과 같은 평면 위치에서 B2_aisle20b_2 를 자름
p_start = mid(ends("B2_entry_0", at_end=False)); s_n = split("B2_aisle20b_2", p_start)
e_n = ends("B3_conn_106_62", at_end=False)
copy_chain(["B2_entry_0", "B2_conn_J_entry_108"], ["B3_entry_0", "B3_conn_J_entry_c"], s_n, e_n, xyz(s_n[0])[2], zb3)
print(f"진입 복사: B2 ({p_start[0]:.1f},{p_start[1]:.1f}) → B3 ({mid(e_n)[0]:.1f},{mid(e_n)[1]:.1f}); 끝점 차이 {np.linalg.norm(mid(e_n)[:2] - mid(ends('B2_conn_J_entry_108'))[:2]):.2f} m")
# 2) B3→B2 진출: B2_exit_0..1 복사, 시작은 B3_conn_131_106 끝
s_n = ends("B3_conn_131_106"); off = np.linalg.norm(mid(s_n)[:2] - mid(ends("B2_exit_0", at_end=False))[:2])
x_end = copy_chain(["B2_exit_0", "B2_exit_1"], ["B3_exit_0", "B3_exit_1"], s_n, None, zb3, zb2, blend_start=10.0)
print(f"진출 복사: B3 ({mid(s_n)[0]:.1f},{mid(s_n)[1]:.1f}) (원본 시작점과 {off:.1f} m, 10 m 에 걸쳐 붙임) → B2 높이 ({mid(x_end)[0]:.1f},{mid(x_end)[1]:.1f})")
# 3) B2 회차로: 왼쪽 U 턴(R 5 m) → B2_aisle21b_0 시작
E = mid(x_end); q = (xyz(nds(LL["B3_exit_1"][1])[-2]) + xyz(nds(LL["B3_exit_1"][2])[-2])) / 2
h = np.arctan2(*(E - q)[:2][::-1]); Rr = 5.0; Cc = E[:2] + Rr * unit(h + np.pi / 2)
th = np.linspace(0, np.pi, 17); U = Cc + Rr * np.c_[np.cos(h - np.pi / 2 + th), np.sin(h - np.pi / 2 + th)]
e_n = ends("B2_aisle21b_0", at_end=False); Tp = mid(e_n); t2 = mid(ends("B2_aisle21b_0"))
dT = (t2 - Tp)[:2]; dT /= np.linalg.norm(dT); dist = np.linalg.norm(Tp[:2] - U[-1])
B = bez(U[-1], unit(h + np.pi), Tp[:2], dT, dist * 0.45, 6.0, 20)
C = np.r_[U, B[1:]]; z = np.r_[np.full(len(U), zb2), np.linspace(zb2, Tp[2], len(B))[1:]]
chain(["B2_turn_0", "B2_turn_1", "B2_turn_2", "B2_turn_3"], C, z, x_end, e_n, [8, 16, 16 + 10], floor="B2")
print(f"B2 회차로: ({E[0]:.1f},{E[1]:.1f}) 방향 {np.degrees(h):.0f}° U 턴 → B2_aisle21b_0 시작 ({Tp[0]:.1f},{Tp[1]:.1f}), {dist:.1f} m")
ET.indent(R, "  "); T.write(f, encoding="utf-8", xml_declaration=True); print("saved", f)
