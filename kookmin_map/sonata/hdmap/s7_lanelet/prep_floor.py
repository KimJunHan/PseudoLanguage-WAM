"""층 주차장 지도(make_parking_map.py 출력) → 층 표시를 붙인 사본 (merge_campus_parking.py 로 교내에 차례로 붙이기 전).
  - lanelet 이름 앞에 층 접두어 (예: B1_aisle3_0, B1_entry_0), parking_lot·parking_space·모든 way 에 floor=B1 태그
  - --floor_ele E: 층 바닥 높이를 E 로 평평하게 (통로·교차·주차면·주차구역 노드). 진입·진출 경사로는 지상 끝 높이 → E 로 호 길이 비례 직선
    (첫 bag 의 지하 3층은 GLIM 이 층을 합쳐 높이가 틀어져 있어 이렇게 다시 잡는다)
  - --street_ele S: 진입 시작·진출 끝(교내 도로에 붙는 쪽) 높이 (기본: 원래 값)
  - pcd 는 바닥 높이 변화만큼 z 이동
  python3 prep_floor.py IN_DIR OUT_DIR B1 [--floor_ele -12.5 --street_ele -13.0]"""
import sys, os, argparse, shutil, numpy as np, xml.etree.ElementTree as ET
ap = argparse.ArgumentParser(); ap.add_argument("inp"); ap.add_argument("out"); ap.add_argument("floor")
ap.add_argument("--floor_ele", type=float); ap.add_argument("--street_ele", type=float)
ap.add_argument("--linear_ramp", action="store_true", help="--floor_ele 없이: 경사로 높이를 양 끝 높이 사이 일정 경사로 (궤적 z 의 급경사 구간 제거)")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
T = ET.parse(f"{a.inp}/lanelet2_map.osm"); R = T.getroot()
tag = lambda e, k: next((t.get("v") for t in e.findall("tag") if t.get("k") == k), None)
def settag(e, k, v):
    t = next((t for t in e.findall("tag") if t.get("k") == k), None)
    if t is None: t = ET.SubElement(e, "tag", k=k)
    t.set("v", v)
N = {n.get("id"): n for n in R.findall("node")}; W = {w.get("id"): w for w in R.findall("way")}
ele = lambda i: float(tag(N[i], "ele") or 0)
nds = lambda w: [n.get("ref") for n in W[w].findall("nd")]
ramp_nodes, floor_nodes = {}, set()
old_floor = []
for r in R.findall("relation"):
    nm = tag(r, "name") or ""
    if tag(r, "type") == "lanelet": settag(r, "name", f"{a.floor}_{nm}")
    settag(r, "floor", a.floor)
    ws = [m.get("ref") for m in r.findall("member") if m.get("type") == "way"]
    if nm.startswith(("entry", "exit")): ramp_nodes.setdefault(nm, []).extend(ws)
    elif nm.startswith(("aisle", "conn")):
        for w in ws: floor_nodes.update(nds(w)); old_floor += [ele(i) for i in nds(w)]
for w in W.values():
    settag(w, "floor", a.floor)
    if tag(w, "type") in ("parking_lot", "parking_space"): floor_nodes.update(nds(w.get("id")))
f0 = float(np.median(old_floor)); dz = (a.floor_ele - f0) if a.floor_ele is not None else 0.0
print(f"{a.floor}: 원래 통로 높이 중앙값 {f0:.2f} → {a.floor_ele if a.floor_ele is not None else f0:.2f} (Δ {dz:+.2f})")
if a.floor_ele is not None:
    for i in floor_nodes: settag(N[i], "ele", "%.3f" % a.floor_ele)
    # 경사로: entry_0..entry_k 를 이어 호 길이 → 높이 직선 (진입: 도로 → 층, 진출: 층 → 도로)
    import re
    for kind in ("entry", "exit"):
        names = sorted([k for k in ramp_nodes if k.startswith(kind + "_")], key=lambda k: int(re.sub(r"\D", "", k) or 0))
        if not names: continue
        for side in ("left", "right"):
            seq = []
            for nm in names:
                r = next(r for r in R.findall("relation") if tag(r, "name") == f"{a.floor}_{nm}")
                w = next(m.get("ref") for m in r.findall("member") if m.get("role") == side)
                ids = nds(w); seq += ids if not seq or seq[-1] != ids[0] else ids[1:]
            P = np.array([[float(tag(N[i], "local_x") or 0), float(tag(N[i], "local_y") or 0)] for i in seq])
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; s /= max(s[-1], 1e-6)
            street = a.street_ele if a.street_ele is not None else ele(seq[0] if kind == "entry" else seq[-1])
            for i, u in zip(seq, s):
                if i in floor_nodes: continue
                z = street + (a.floor_ele - street) * (u if kind == "entry" else 1 - u); settag(N[i], "ele", "%.3f" % z)
        print(f"  {kind}: {len(names)} lanelet, 도로 {street:.2f} → 층 {a.floor_ele:.2f}")
if a.floor_ele is None and a.linear_ramp:
    import re
    for kind in ("entry", "exit"):
        names = sorted([k for k in ramp_nodes if k.startswith(kind + "_")], key=lambda k: int(re.sub(r"\D", "", k) or 0))
        if not names: continue
        for side in ("left", "right"):
            seq = []
            for nm in names:
                r = next(r for r in R.findall("relation") if tag(r, "name") == f"{a.floor}_{nm}")
                w = next(m.get("ref") for m in r.findall("member") if m.get("role") == side)
                ids = nds(w); seq += ids if not seq or seq[-1] != ids[0] else ids[1:]
            P = np.array([[float(tag(N[i], "local_x") or 0), float(tag(N[i], "local_y") or 0)] for i in seq])
            s_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; L = max(s_[-1], 1e-6)
            z0, z1 = ele(seq[0]), ele(seq[-1])
            for i, u in zip(seq[1:-1], s_[1:-1] / L): settag(N[i], "ele", "%.3f" % (z0 + (z1 - z0) * u))
        print(f"  {kind}: 일정 경사 {z0:.2f} → {z1:.2f} over {L:.1f} m ({abs(z1 - z0) / L * 100:.0f}%)")
ET.indent(R, "  "); T.write(f"{a.out}/lanelet2_map.osm", encoding="utf-8", xml_declaration=True)
for f in ("map_projector_info.yaml",):
    if os.path.exists(f"{a.inp}/{f}"): shutil.copy(f"{a.inp}/{f}", a.out)
# pcd z 이동
src = f"{a.inp}/pointcloud_map.pcd"
if os.path.exists(src):
    fh = open(src, "rb"); hdr = []
    while True:
        l = fh.readline(); hdr.append(l)
        if l.startswith(b"DATA"): break
    H = {l.split()[0].decode(): l.split()[1:] for l in hdr if l.strip() and not l.startswith(b"#")}
    n = int(H["POINTS"][0]); fields = [x.decode() for x in H["FIELDS"]]; size = [int(x) for x in H["SIZE"]]
    rec = sum(size); D = np.frombuffer(fh.read(n * rec), np.uint8).reshape(n, rec).copy()
    zoff = sum(size[:fields.index("z")]); z = D[:, zoff:zoff + 4].copy().view("<f4")[:, 0] + dz
    D[:, zoff:zoff + 4] = z.astype("<f4").view(np.uint8).reshape(n, 4)
    with open(f"{a.out}/pointcloud_map.pcd", "wb") as fo: fo.write(b"".join(hdr)); fo.write(D.tobytes())
print("saved", a.out)
