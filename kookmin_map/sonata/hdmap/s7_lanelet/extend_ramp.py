"""층 진입·진출 lanelet 을 다른 지도의 진입·진출 경로(같은 출입구를 지나 교내 도로까지 이어진 것)로 늘린다.
새 bag 이 출입구 앞에서 녹화를 시작/종료해 진입 시작·진출 끝이 교내 도로(r5)에 닿지 않을 때 사용.
  - 진입: 참조 진입 중심선의 시작 ~ 층 진입 시작에 가장 가까운 점까지를 층 {P}entry_0 경계 앞에 붙임
  - 진출: 참조 진출 중심선의 층 진출 끝에 가장 가까운 점 ~ 끝을 층 마지막 {P}exit 경계 뒤에 붙임
  높이는 참조 쪽 도로 끝(--street_ele) ↔ 층 진입/진출 끝 높이를 직선으로.
  python3 extend_ramp.py FLOOR_DIR(prep_floor 출력, 덮어씀) REF_PARKING_DIR PREFIX [--street_ele -13.0]"""
import sys, re, argparse, numpy as np, xml.etree.ElementTree as ET, lanelet2
from lanelet2.io import Origin
from lanelet2.projection import UtmProjector
ap = argparse.ArgumentParser(); ap.add_argument("floor"); ap.add_argument("ref"); ap.add_argument("prefix"); ap.add_argument("--street_ele", type=float, default=-13.0)
a = ap.parse_args(); PJ = UtmProjector(Origin(37.611848630, 126.995243132)); pf = a.prefix
tag = lambda e, k: next((t.get("v") for t in e.findall("tag") if t.get("k") == k), None)
def load(p):
    T = ET.parse(p); R = T.getroot()
    N = {n.get("id"): n for n in R.findall("node")}; W = {w.get("id"): w for w in R.findall("way")}
    Ls = {tag(r, "name"): r for r in R.findall("relation") if tag(r, "type") == "lanelet"}
    return T, R, N, W, Ls
def xyz(n):
    if tag(n, "local_x") is not None: return np.array([float(tag(n, "local_x")), float(tag(n, "local_y")), float(tag(n, "ele") or 0)])
    p = PJ.forward(lanelet2.core.GPSPoint(float(n.get("lat")), float(n.get("lon")), 0)); return np.array([p.x, p.y, float(tag(n, "ele") or 0)])
def bnd(r, role, W, N): w = next(m.get("ref") for m in r.findall("member") if m.get("role") == role); return w, [x.get("ref") for x in W[w].findall("nd")]
def centre_chain(Ls, W, N, names):
    C = []
    for nm in names:
        _, l = bnd(Ls[nm], "left", W, N); _, r = bnd(Ls[nm], "right", W, N)
        A = np.array([xyz(N[i]) for i in l]); B = np.array([xyz(N[i]) for i in r])
        s = lambda P: np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1))]
        u = np.linspace(0, 1, max(2, int(s(A)[-1]) + 1)); c = (np.array([np.interp(u * s(A)[-1], s(A), A[:, k]) for k in range(2)]).T + np.array([np.interp(u * s(B)[-1], s(B), B[:, k]) for k in range(2)]).T) / 2
        C += list(c if not C else c[1:])
    return np.array(C)
key = lambda k: int(re.sub(r"\D", "", k.rsplit("_", 1)[-1]) or 0)
_, _, RN, RW, RL = load(f"{a.ref}/lanelet2_map.osm")
T, R, N, W, Ls = load(f"{a.floor}/lanelet2_map.osm")
mx = max(int(e.get("id")) for e in R if e.get("id")); nid = [mx + 10]
def new_node(p, z):
    nid[0] += 1; g = PJ.reverse(lanelet2.core.BasicPoint3d(p[0], p[1], z))
    n = ET.Element("node", id=str(nid[0]), lat="%.9f" % g.lat, lon="%.9f" % g.lon)
    for k, v in (("local_x", "%.3f" % p[0]), ("local_y", "%.3f" % p[1]), ("ele", "%.3f" % z)): ET.SubElement(n, "tag", k=k, v=v)
    R.insert(0, n); N[n.get("id")] = n; return n.get("id")
for kind in ("entry", "exit"):
    rn = sorted([k for k in RL if k.startswith(kind + "_")], key=key); C = centre_chain(RL, RW, RN, rn)
    fn = sorted([k for k in Ls if k.startswith(f"{pf}{kind}_")], key=key); tgt = Ls[fn[0] if kind == "entry" else fn[-1]]
    _, l = bnd(tgt, "left", W, N); _, r = bnd(tgt, "right", W, N)
    end = (xyz(N[l[0]]) + xyz(N[r[0]])) / 2 if kind == "entry" else (xyz(N[l[-1]]) + xyz(N[r[-1]])) / 2
    wid = np.linalg.norm((xyz(N[l[0 if kind == 'entry' else -1]]) - xyz(N[r[0 if kind == 'entry' else -1]]))[:2])
    j = int(np.argmin(np.linalg.norm(C - end[:2], axis=1))); dj = np.linalg.norm(C[j] - end[:2])
    seg = C[:j] if kind == "entry" else C[j + 1:]
    # 끝 6 m 는 층 쪽 끝점으로 서서히 붙임
    seg = seg[np.linalg.norm(seg - end[:2], axis=1) > 1.0]
    if len(seg) < 2: print(f"{pf}{kind}: 늘일 구간 없음 (가장 가까운 거리 {dj:.1f} m)"); continue
    full = np.vstack([seg, end[None, :2]]) if kind == "entry" else np.vstack([end[None, :2], seg])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(full, axis=0), axis=1))]; u = s / s[-1]
    z = (a.street_ele + (end[2] - a.street_ele) * u) if kind == "entry" else (end[2] + (a.street_ele - end[2]) * u)
    tg = np.gradient(full, axis=0); tg /= np.linalg.norm(tg, axis=1)[:, None]; nrm = np.c_[-tg[:, 1], tg[:, 0]]
    for role, ids, sgn in (("left", l, 1), ("right", r, -1)):
        P = full + sgn * nrm * wid / 2
        new = [new_node(p, zz) for p, zz in zip(P[:-1] if kind == "entry" else P[1:], z[:-1] if kind == "entry" else z[1:])]
        w = W[next(m.get("ref") for m in tgt.findall("member") if m.get("role") == role)]
        nds = w.findall("nd")
        if kind == "entry":
            for i, x in enumerate(new): w.insert(i, ET.Element("nd", ref=x))
        else:
            pos = list(w).index(nds[-1]) + 1
            for i, x in enumerate(new): w.insert(pos + i, ET.Element("nd", ref=x))
    print(f"{pf}{kind}: 참조 {kind} 중심선 {s[-1]:.0f} m 붙임 (층 끝점까지 {dj:.1f} m), 폭 {wid:.2f} m, 높이 {a.street_ele} ↔ {end[2]:.2f}")
ET.indent(R, "  "); T.write(f"{a.floor}/lanelet2_map.osm", encoding="utf-8", xml_declaration=True)
