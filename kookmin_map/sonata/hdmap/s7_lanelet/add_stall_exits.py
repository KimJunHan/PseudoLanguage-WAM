"""주차면마다 출차 lanelet 추가: Autoware 경로 계획은 출발 위치에서 차 방향과 45° 안으로 맞는 lanelet 이 있어야 하는데,
주차한 차는 통로와 거의 직각이라 주차면에서 출발하는 경로가 '빈 경로'로 실패한다.
→ 칸 안쪽(중심에서 1.5 m 안)부터 칸 밖으로 나와 통로 lanelet 시작점으로 합류하는 짧은 lanelet ({P}out_<칸 way id>)을 만든다.
   차는 앞이 통로를 향하게(후진 주차) 세워야 출발 방향이 맞는다 (psim_parking.py --reverse_in).
   합류 대상: 칸 앞(통로 쪽 끝)에서 통로 방향으로 4–16 m 앞에 시작점이 있는 통로 lanelet, 횡거리 ≤ 7 m, 그중 가장 가까운 것
  python3 add_stall_exits.py FLOOR_DIR PREFIX   (prep_floor.py 출력, 덮어씀)"""
import sys, math, numpy as np, xml.etree.ElementTree as ET, lanelet2
from lanelet2.io import Origin
from lanelet2.projection import UtmProjector
D, pf = sys.argv[1].rstrip("/"), sys.argv[2]; PJ = UtmProjector(Origin(37.611848630, 126.995243132)); W_ = 2.75
T = ET.parse(f"{D}/lanelet2_map.osm"); R = T.getroot()
tag = lambda e, k: next((t.get("v") for t in e.findall("tag") if t.get("k") == k), None)
N = {n.get("id"): n for n in R.findall("node")}; W = {w.get("id"): w for w in R.findall("way")}
xyz = lambda i: np.array([float(tag(N[i], "local_x")), float(tag(N[i], "local_y")), float(tag(N[i], "ele") or 0)])
nds = lambda w: [x.get("ref") for x in W[w].findall("nd")]
aisles = []
for r in R.findall("relation"):
    nm = tag(r, "name") or ""
    if tag(r, "type") != "lanelet" or not nm.startswith(pf + "aisle"): continue
    b = {m.get("role"): m.get("ref") for m in r.findall("member")}; l, rr = nds(b["left"]), nds(b["right"])
    p0 = (xyz(l[0]) + xyz(rr[0])) / 2; p1 = (xyz(l[1]) + xyz(rr[1])) / 2; d = (p1 - p0)[:2]; d /= np.linalg.norm(d)
    aisles.append((nm, l[0], rr[0], p0, d))
mx = max(int(e.get("id")) for e in R if e.get("id")); nid = [mx + 10]
def node(p):
    nid[0] += 1; g = PJ.reverse(lanelet2.core.BasicPoint3d(p[0], p[1], p[2]))
    n = ET.Element("node", id=str(nid[0]), lat="%.9f" % g.lat, lon="%.9f" % g.lon)
    for k, v in (("local_x", "%.3f" % p[0]), ("local_y", "%.3f" % p[1]), ("ele", "%.3f" % p[2])): ET.SubElement(n, "tag", k=k, v=v)
    R.insert(0, n); N[n.get("id")] = n; return n.get("id")
def way(ids, tags):
    nid[0] += 1; w = ET.SubElement(R, "way", id=str(nid[0]))
    for i in ids: ET.SubElement(w, "nd", ref=i)
    for k, v in tags.items(): ET.SubElement(w, "tag", k=k, v=v)
    W[w.get("id")] = w; return w.get("id")
added = miss = 0
for sw in [w for w in list(W.values()) if tag(w, "type") == "parking_space"]:
    a_, b_ = nds(sw.get("id"))[:2]; A, B = xyz(a_), xyz(b_)                 # A: 통로 쪽 끝, B: 안쪽 끝
    out = (A - B)[:2]; L = np.linalg.norm(out); out /= L
    P0 = (A + B) / 2 - np.r_[out, 0] * 1.5; front = A[:2]
    best = None
    for nm, ln, rn, p, d in aisles:
        v = p[:2] - front; along = v @ d; lat = abs(v @ np.array([-d[1], d[0]]))
        if 4.0 <= along <= 16.0 and lat <= 7.0 and (out @ d) > -0.3:
            sc = along + 2 * lat
            if best is None or sc < best[0]: best = (sc, nm, ln, rn, p, d)
    if best is None: miss += 1; continue
    _, nm, ln, rn, p3, d3 = best
    P3 = p3; k = max(2.0, np.linalg.norm(P3[:2] - P0[:2]) / 2.5)
    C0, C1, C2, C3 = P0[:2], P0[:2] + out * k, P3[:2] - d3 * k, P3[:2]
    t = np.linspace(0, 1, 12)[:, None]; C = (1 - t) ** 3 * C0 + 3 * (1 - t) ** 2 * t * C1 + 3 * (1 - t) * t ** 2 * C2 + t ** 3 * C3
    z = np.linspace(P0[2], P3[2], len(C)); tg = np.gradient(C, axis=0); tg /= np.linalg.norm(tg, axis=1)[:, None]; nr = np.c_[-tg[:, 1], tg[:, 0]]
    left = [node(np.r_[c + n_ * W_ / 2, zz]) for c, n_, zz in zip(C[:-1], nr[:-1], z[:-1])] + [ln]
    right = [node(np.r_[c - n_ * W_ / 2, zz]) for c, n_, zz in zip(C[:-1], nr[:-1], z[:-1])] + [rn]
    lw, rw = way(left, dict(type="line_thin", subtype="dashed", color="white")), way(right, dict(type="line_thin", subtype="dashed", color="white"))
    nid[0] += 1; r = ET.SubElement(R, "relation", id=str(nid[0]))
    ET.SubElement(r, "member", type="way", role="left", ref=lw); ET.SubElement(r, "member", type="way", role="right", ref=rw)
    for k_, v_ in dict(type="lanelet", subtype="road", location="urban", one_way="yes", speed_limit="10", name=f"{pf}out_{sw.get('id')}", **{"participant:vehicle": "yes"}).items():
        ET.SubElement(r, "tag", k=k_, v=v_)
    fl = tag(sw, "floor")
    if fl: ET.SubElement(r, "tag", k="floor", v=fl)
    added += 1
ET.indent(R, "  "); T.write(f"{D}/lanelet2_map.osm", encoding="utf-8", xml_declaration=True)
print(f"{pf}: 출차 lanelet {added} 개 (합류할 통로 못 찾음 {miss})")
