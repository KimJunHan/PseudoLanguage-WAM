"""교내 지도(Kookmin) + 지하주차장 지도(Kookmin_parking) 합치기 → 교내 어디서든 주차장 진입·주차 경로 가능.
같은 원점(LocalCartesianUTM 37.611848630, 126.995243132)·같은 높이 기준이라 좌표는 그대로 쓴다.
연결: 주차장 진입 첫 lanelet(entry_0) 시작점이 놓인 교내 lanelet 을 그 지점에서 둘로 나눠 앞쪽 끝을 entry_0 시작과 공유,
      진출 마지막 lanelet(exit_N) 끝점이 놓인 교내 lanelet 을 그 지점에서 나눠 뒤쪽 시작을 exit_N 끝과 공유.
      진입·진출 경계는 끝 BLEND m 에 걸쳐 교내 차선 경계 쪽으로 서서히 옮김(꺾임 방지).
  python3 merge_campus_parking.py CAMPUS_DIR PARKING_DIR OUT_DIR   (sv 컨테이너 시스템 python3: lanelet2)
  CARLA 용: CAMPUS=Kookmin_carla --flat --pcd campus 뒤 make_carla_parking_props.py 로 주차장 위 건물 제거"""
import sys, os, json, argparse, numpy as np, xml.etree.ElementTree as ET, lanelet2
from lanelet2.io import Origin
from lanelet2.projection import UtmProjector
ap = argparse.ArgumentParser(); ap.add_argument("campus"); ap.add_argument("parking"); ap.add_argument("out")
ap.add_argument("--blend", type=float, default=10.0)
ap.add_argument("--host", default="campus", help="campus: 교내 도로에만 붙임, 예 B1_: 그 층 lanelet 에 붙임(아래층 경사로가 위층 통로에서 시작)")
ap.add_argument("--prefix", default="", help="층 접두어가 붙은 지도(prep_floor.py)면 예: B1_ → B1_entry_0 / B1_exit_N 을 찾음")
ap.add_argument("--flat", action="store_true", help="모든 높이 0 (CARLA 평지 월드용, 예: CAMPUS=Kookmin_carla)")
ap.add_argument("--pcd", default="merge", choices=["merge", "campus"], help="campus: 교내 pcd 만 복사 (CARLA 는 라이다 스캔 pcd)")
a = ap.parse_args()
P = UtmProjector(Origin(37.611848630, 126.995243132))
TC, TP = ET.parse(f"{a.campus}/lanelet2_map.osm"), ET.parse(f"{a.parking}/lanelet2_map.osm"); RC, RP = TC.getroot(), TP.getroot()
tag = lambda e, k: next((t.get("v") for t in e.findall("tag") if t.get("k") == k), None)
def settag(e, k, v):
    t = next((t for t in e.findall("tag") if t.get("k") == k), None)
    if t is None: t = ET.SubElement(e, "tag", k=k)
    t.set("v", v)
# 1) 주차장 id 를 교내 최대 id 뒤로 밀기
mx = max(int(e.get("id")) for e in RC if e.get("id")); off = (mx // 100000 + 1) * 100000
for e in RP:
    if e.get("id"): e.set("id", str(int(e.get("id")) + off))
    for c in e:
        if c.tag == "nd": c.set("ref", str(int(c.get("ref")) + off))
        if c.tag == "member": c.set("ref", str(int(c.get("ref")) + off))
# 2) 노드 좌표(로컬)
N = {}
for R in (RC, RP):
    for e in R.findall("node"):
        p = P.forward(lanelet2.core.GPSPoint(float(e.get("lat")), float(e.get("lon")), float(tag(e, "ele") or 0)))
        N[e.get("id")] = [e, np.array([p.x, p.y, float(tag(e, "ele") or 0)])]
W = {e.get("id"): e for R in (RC, RP) for e in R.findall("way")}
nds = lambda w: [n.get("ref") for n in W[w].findall("nd")]
def lanelets(R): return {r.get("id"): r for r in R.findall("relation") if tag(r, "type") == "lanelet"}
LC, LP = lanelets(RC), lanelets(RP)
def bounds(r): return {m.get("role"): m.get("ref") for m in r.findall("member")}
def xy(ids): return np.array([N[i][1] for i in ids])
def centre(r):
    b = bounds(r); L, Rr = xy(nds(b["left"])), xy(nds(b["right"]))
    t = np.linspace(0, 1, 50)
    res = lambda A: np.array([np.interp(t * np.r_[0, np.cumsum(np.linalg.norm(np.diff(A[:, :2], axis=0), axis=1))][-1], np.r_[0, np.cumsum(np.linalg.norm(np.diff(A[:, :2], axis=0), axis=1))], A[:, k]) for k in range(3)]).T
    return (res(L) + res(Rr)) / 2
def find_host(pt, hd):
    """pt 근처를 같은 방향으로 지나는 교내 lanelet"""
    best = None
    import re
    for rid, r in LC.items():
        nm_ = tag(r, "name") or ""
        if (a.host == "campus" and re.match(r"^B\d_", nm_)) or (a.host != "campus" and not nm_.startswith(a.host)): continue
        c = centre(r); d = np.linalg.norm(c[:, :2] - pt[:2], axis=1); i = int(np.argmin(d)); j = min(i + 1, len(c) - 1); i0 = j - 1
        h = np.arctan2(*(c[j, :2] - c[i0, :2])[::-1]); dh = abs((h - hd + np.pi) % (2 * np.pi) - np.pi)
        if dh < np.radians(45) and (best is None or d[i] < best[0]): best = (d[i], rid)
    return best
newid = [off * 3]
def nid(): newid[0] += 1; return str(newid[0])
def split(rid, pt, name_a):
    """교내 lanelet rid 를 pt 에서 둘로: 앞쪽은 새 relation(name_a), 원래 relation 은 뒤쪽. 자른 점(좌,우 노드 id) 반환"""
    r = LC[rid]; b = bounds(r); cut = {}
    for role in ("left", "right"):
        ids = nds(b[role]); A = xy(ids); k = int(np.argmin(np.linalg.norm(A[1:-1, :2] - pt[:2], axis=1))) + 1
        cut[role] = ids[k]
        for part, sub in (("a", ids[:k + 1]), ("b", ids[k:])):
            w = ET.SubElement(RC, "way", id=nid())
            for i in sub: ET.SubElement(w, "nd", ref=i)
            for t in W[b[role]].findall("tag"): ET.SubElement(w, "tag", k=t.get("k"), v=t.get("v"))
            W[w.get("id")] = w; cut[role + part] = w.get("id")
    ra = ET.SubElement(RC, "relation", id=nid())
    ET.SubElement(ra, "member", type="way", role="left", ref=cut["lefta"]); ET.SubElement(ra, "member", type="way", role="right", ref=cut["righta"])
    for t in r.findall("tag"): ET.SubElement(ra, "tag", k=t.get("k"), v=t.get("v") if t.get("k") != "name" else name_a)
    if tag(ra, "name") is None: ET.SubElement(ra, "tag", k="name", v=name_a)
    for m in r.findall("member"):
        if m.get("role") in ("left", "right"): m.set("ref", cut[m.get("role") + "b"])
    LC[ra.get("id")] = ra
    return cut["left"], cut["right"], ra.get("id")
def attach(pr, cl, cr, at_start):
    """주차장 lanelet pr 의 시작(또는 끝) 경계점을 교내 노드 cl, cr 로 바꾸고 BLEND m 에 걸쳐 경계 이동"""
    b = bounds(pr); rep = {}
    for role, cn in (("left", cl), ("right", cr)):
        ids = nds(b[role]); seq = ids if at_start else ids[::-1]; A = xy(seq)
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(A[:, :2], axis=0), axis=1))]; d = N[cn][1] - A[0]
        for i, s_ in zip(seq[1:], s[1:]):
            w = max(0.0, 1 - s_ / a.blend)
            if w <= 0: break
            if i in rep: continue
            q = N[i][1] + w * d; rep[i] = 1; N[i][1] = q
            g = P.reverse(lanelet2.core.BasicPoint3d(q[0], q[1], q[2])); e = N[i][0]
            e.set("lat", "%.9f" % g.lat); e.set("lon", "%.9f" % g.lon); settag(e, "ele", "%.3f" % q[2])
            if tag(e, "local_x") is not None: settag(e, "local_x", "%.3f" % q[0]); settag(e, "local_y", "%.3f" % q[1])
        nl = W[b[role]].findall("nd"); (nl[0] if at_start else nl[-1]).set("ref", cn)
        print(f"  {tag(pr, 'name')} {role} {'시작' if at_start else '끝'} 이동 {np.linalg.norm(d[:2]):.2f} m, dz {d[2]:+.2f} m")
byname = {tag(r, "name"): r for r in LP.values()}
pf = a.prefix; ent = byname[pf + "entry_0"]; ex = byname[max((k for k in byname if k and k.startswith(pf + "exit_")), key=lambda k: int(k[len(pf):].split("_")[1]))]
ce, cx = centre(ent), centre(ex)
he = np.arctan2(*(ce[3, :2] - ce[0, :2])[::-1]); hx = np.arctan2(*(cx[-1, :2] - cx[-4, :2])[::-1])
de, re_ = find_host(ce[0], he); dx, rx = find_host(cx[-1], hx)
print(f"진입: entry_0 시작 ({ce[0,0]:.1f},{ce[0,1]:.1f}) → 교내 {tag(LC[re_], 'name')} ({de:.1f} m)")
print(f"진출: {tag(ex, 'name')} 끝 ({cx[-1,0]:.1f},{cx[-1,1]:.1f}) → 교내 {tag(LC[rx], 'name')} ({dx:.1f} m)")
assert de < 3 and dx < 3, "교내 차선과 너무 멂"
nm_e, nm_x = tag(LC[re_], "name"), tag(LC[rx], "name")
cl, cr, _ = split(re_, ce[0], nm_e + "_a"); attach(ent, cl, cr, True)
# 진출: 교내 lanelet 을 끝점에서 나누고 뒤쪽(원래 relation) 시작점 = 진출 끝
cl, cr, _ = split(rx, cx[-1], nm_x + "_a"); attach(ex, cl, cr, False)
for w in [w for w in list(W) if not any(m.get("ref") == w for R in (RC, RP) for r in R.findall("relation") for m in r.findall("member"))]:
    for R in (RC,):
        if W[w] in list(R) and tag(W[w], "type") in ("line_thin", "virtual", "road_border") and w.isdigit() and int(w) <= mx: R.remove(W[w])
if a.flat:
    for e, q in N.values(): settag(e, "ele", "0.00"); q[2] = 0.0
# 3) 합쳐 쓰기: 노드 → 웨이 → 관계
out = ET.Element("osm", version="0.6", generator="kookmin merge_campus_parking.py"); ET.SubElement(out, "MetaInfo", format_version="1", map_version="1")
for kind in ("node", "way", "relation"):
    for R in (RC, RP):
        for e in R.findall(kind): out.append(e)
os.makedirs(a.out, exist_ok=True); ET.indent(out, "  "); ET.ElementTree(out).write(f"{a.out}/lanelet2_map.osm", encoding="utf-8", xml_declaration=True)
os.system(f"cp {a.campus}/map_projector_info.yaml {a.out}/")
# 4) 점군: 두 pcd 이어붙이기 (x y z 만)
def readpcd(f):
    h = []; fh = open(f, "rb")
    while True:
        l = fh.readline().decode(); h.append(l)
        if l.startswith("DATA"): break
    H = {l.split()[0]: l.split()[1:] for l in h if l.strip() and not l.startswith("#")}
    n = int(H["POINTS"][0]); fields = H["FIELDS"]; size = list(map(int, H["SIZE"])); typ = H["TYPE"]; cnt = list(map(int, H.get("COUNT", ["1"] * len(fields))))
    assert H["DATA"][0] == "binary", f
    dt = np.dtype([(f_, {("F", 4): "<f4", ("F", 8): "<f8", ("U", 1): "u1", ("U", 2): "<u2", ("U", 4): "<u4", ("I", 4): "<i4"}[(t, s)], (c,)) if c > 1 else (f_, {("F", 4): "<f4", ("F", 8): "<f8", ("U", 1): "u1", ("U", 2): "<u2", ("U", 4): "<u4", ("I", 4): "<i4"}[(t, s)]) for f_, s, t, c in zip(fields, size, typ, cnt)])
    D = np.frombuffer(fh.read(n * dt.itemsize), dt, n); return np.c_[D["x"], D["y"], D["z"]].astype(np.float32)
X = np.vstack([readpcd(f"{a.campus}/pointcloud_map.pcd")] + ([readpcd(f"{a.parking}/pointcloud_map.pcd")] if a.pcd == "merge" else []))
with open(f"{a.out}/pointcloud_map.pcd", "wb") as f:
    f.write(f"# .PCD v0.7\nVERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\nWIDTH {len(X)}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {len(X)}\nDATA binary\n".encode()); f.write(X.tobytes())
json.dump(dict(campus=a.campus, parking=a.parking, id_offset=off, entry_host=nm_e, exit_host=nm_x, points=int(len(X))), open(f"{a.out}/build_info.json", "w"), indent=1)
print("saved", a.out, "lanelets", len(LC) + len(LP), "points", len(X))
