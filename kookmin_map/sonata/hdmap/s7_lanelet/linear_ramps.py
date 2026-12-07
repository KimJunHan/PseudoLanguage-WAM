"""합친 지도(merge_campus_parking.py 출력)에서 층 경사로를 일정 경사로 다시 깐다.
새 bag 의 B1↔B2 경사로는 lanelet 이 7–14 m 뿐이라, 합칠 때 끝점이 위층 노드(높이)에 붙으면 30–55% 급경사가 된다.
→ 진입은 entry lanelet + 이어지는 층 lanelet, 진출은 앞선 층 lanelet + exit lanelet 을 MIN_LEN m 이상으로 묶어
   양 끝(위층 접합 노드, 층 바닥) 높이 사이를 호 길이에 비례한 일정 경사로 바꾼다 (좌·우 경계 따로).
  python3 linear_ramps.py MAP_DIR B2 [--min_len 25]"""
import sys, re, argparse, numpy as np, xml.etree.ElementTree as ET
ap = argparse.ArgumentParser(); ap.add_argument("map"); ap.add_argument("floors", nargs="+"); ap.add_argument("--min_len", type=float, default=25.0)
a = ap.parse_args(); f = a.map.rstrip("/") + "/lanelet2_map.osm"
T = ET.parse(f); R = T.getroot()
tag = lambda e, k: next((t.get("v") for t in e.findall("tag") if t.get("k") == k), None)
def settag(e, k, v):
    t = next((t for t in e.findall("tag") if t.get("k") == k), None)
    t.set("v", v) if t is not None else ET.SubElement(e, "tag", k=k, v=v)
N = {n.get("id"): n for n in R.findall("node")}; W = {w.get("id"): [x.get("ref") for x in w.findall("nd")] for w in R.findall("way")}
LL = {}
for r in R.findall("relation"):
    if tag(r, "type") != "lanelet": continue
    b = {m.get("role"): m.get("ref") for m in r.findall("member")}
    LL[r.get("id")] = (tag(r, "name") or "", W[b["left"]], W[b["right"]])
xy = lambda i: np.array([float(tag(N[i], "local_x")), float(tag(N[i], "local_y"))])
ln = lambda ids: float(np.linalg.norm(np.diff(np.array([xy(i) for i in ids]), axis=0), axis=1).sum())
key = lambda nm: int(re.sub(r"\D", "", nm.rsplit("_", 1)[-1]) or 0)
for F in a.floors:
    fz = float(np.median([float(tag(N[i], "ele")) for k, v in LL.items() if v[0].startswith(F + "_aisle") for i in v[1] + v[2]]))   # 층 바닥 높이
    print(f"{F} 바닥 높이 (통로 노드 중앙값) {fz:.2f}")
    for kind in ("entry", "exit"):
        chain = sorted([k for k, v in LL.items() if v[0].startswith(f"{F}_{kind}_")], key=lambda k: key(LL[k][0]))
        if not chain: continue
        L = sum(ln(LL[k][1]) for k in chain)
        while L < a.min_len:                                  # 층 쪽으로 늘림 (출차·교차 연결 lanelet 제외, 같은 층 통로만)
            if kind == "entry":
                l, r = LL[chain[-1]][1][-1], LL[chain[-1]][2][-1]
                nx = [k for k, v in LL.items() if v[1][0] == l and v[2][0] == r and v[0].startswith(F + "_") and "_out_" not in v[0] and k not in chain]
                if not nx: break
                chain.append(nx[0])
            else:
                l, r = LL[chain[0]][1][0], LL[chain[0]][2][0]
                nx = [k for k, v in LL.items() if v[1][-1] == l and v[2][-1] == r and v[0].startswith(F + "_") and "_out_" not in v[0] and k not in chain]
                if not nx: break
                chain.insert(0, nx[0])
            L = sum(ln(LL[k][1]) for k in chain)
        for side in (1, 2):
            seq = []
            for k in chain:
                ids = LL[k][side]; seq += ids if not seq or seq[-1] != ids[0] else ids[1:]
            P = np.array([xy(i) for i in seq]); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
            z0, z1 = float(tag(N[seq[0]], "ele")), float(tag(N[seq[-1]], "ele"))   # 위층 접합 노드 높이는 그대로
            if kind == "entry": z1 = fz; settag(N[seq[-1]], "ele", "%.3f" % fz)
            else: z0 = fz; settag(N[seq[0]], "ele", "%.3f" % fz)
            for i, u in zip(seq[1:-1], s[1:-1] / s[-1]): settag(N[i], "ele", "%.3f" % (z0 + (z1 - z0) * u))
        print(f"{F} {kind}: {[LL[k][0] for k in chain]}  {z0:.2f} → {z1:.2f} over {s[-1]:.1f} m ({abs(z1 - z0) / s[-1] * 100:.0f}%)")
    # 경사로와 노드를 공유하는 다른 lanelet(합류·분기 연결 등): 끝 노드만 경사로 높이로 바뀌고 가운데 노드는 그대로라
    # 마지막 구간에 절벽(예: B2_conn_J_exit_112 −16.4 → −14.1 m 를 1.4 m 에)이 생김 → 경계마다 양 끝 높이 사이를 호 길이 비례로 다시 깖
        moved = set()
        for k in chain: moved.update(LL[k][1]); moved.update(LL[k][2])
        nfix = 0
        for k, (nm_, lb, rb) in LL.items():
            if k in chain or not nm_.startswith(F + "_") or "_out_" in nm_ or not (set(lb) | set(rb)) & moved: continue
            for seq in (lb, rb):
                if len(seq) < 3: continue
                P = np.array([xy(i) for i in seq]); s_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
                za, zb = float(tag(N[seq[0]], "ele")), float(tag(N[seq[-1]], "ele"))
                for i, u in zip(seq[1:-1], s_[1:-1] / max(s_[-1], 1e-6)):
                    if i not in moved: settag(N[i], "ele", "%.3f" % (za + (zb - za) * u))
            nfix += 1
        print(f"{F}: 경사로와 맞닿은 lanelet {nfix} 개 높이 다시 깖")
ET.indent(R, "  "); T.write(f, encoding="utf-8", xml_declaration=True)
