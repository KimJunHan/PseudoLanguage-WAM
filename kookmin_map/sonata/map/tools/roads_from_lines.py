"""QGIS 에서 그린 주행 경로 선(겹쳐도 됨) → 도로망(겹치지 않는 도로 구간 + 교차로) JSON.

사람이 그린 선은 같은 도로를 여러 번 지나간다(예: 모든 경로가 도서관 앞 도로를 공유).
선을 차례로 보면서 이미 만든 도로에서 SHARE m 이내인 부분은 공유 구간으로 보고 버리고,
새로 벗어나는 부분만 새 도로로 추가한다. 새 도로가 기존 도로에서 갈라지거나 합류하는 점은
기존 도로를 그 점에서 나눠 교차로로 만든다. 가까운 교차로는 하나로 합치고, 두 도로만 만나는
교차로(단순 이음매)는 한 도로로 잇는다.

    python3 roads_from_lines.py road.shp roads.json [--order 3,1,2,4,5]
    → make_lanelet2.py OUT --roads roads.json
"""
import json
import math
import sys

import numpy as np

SHARE = 6.0          # 기존 도로와 이 거리 이내면 같은 도로로 본다 [m]
MIN_RUN = 12.0       # 이보다 짧은 새 구간은 손떨림으로 보고 무시 [m]
MERGE_J = 20.0       # 이 거리 안의 교차로는 하나로 합친다 [m] (광장처럼 넓은 교차로)
SMOOTH = 7           # 이동평균 창(1 m 간격 점 개수) — 손으로 그린 선의 떨림 제거
X_OFF, Y_OFF = 199000.0, 556000.0


def load_lines(path):
    """shp(아무 좌표계) → EPSG:5186 축약 좌표 선들 {id: Nx2}."""
    from qgis.core import (QgsApplication, QgsCoordinateReferenceSystem, QgsCoordinateTransform, QgsGeometry,
                           QgsProject, QgsVectorLayer)
    app = QgsApplication([], False)
    app.initQgis()
    lay = QgsVectorLayer(path, "r", "ogr")
    tr = QgsCoordinateTransform(lay.crs(), QgsCoordinateReferenceSystem("EPSG:5186"), QgsProject.instance())
    out = {}
    for f in lay.getFeatures():
        g = QgsGeometry(f.geometry())
        g.transform(tr)
        ln = g.asMultiPolyline()[0] if g.isMultipart() else g.asPolyline()
        key = int(f["id"]) if "id" in f.fields().names() and f["id"] is not None else f.id()
        out[key] = np.array([(p.x() - X_OFF, p.y() - Y_OFF) for p in ln])
    return out


def resample(p, step=1.0):
    seg = np.hypot(*np.diff(p, axis=0).T)
    keep = np.r_[True, seg > 1e-6]
    p = p[keep]
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    t = np.linspace(0, s[-1], max(2, int(s[-1] / step) + 1))
    return np.c_[np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])]


def smooth(p, w=SMOOTH):
    if len(p) <= w:
        return p
    k = np.ones(w) / w
    q = p.copy()
    h = w // 2
    for d in range(2):
        q[h:-h, d] = np.convolve(p[:, d], k, mode="valid")
    return q


def nearest(seg, pt):
    d = np.hypot(seg[:, 0] - pt[0], seg[:, 1] - pt[1])
    i = int(d.argmin())
    return i, d[i]


def main():
    src, dst = sys.argv[1], sys.argv[2]
    lines = load_lines(src)
    order = [int(x) for x in sys.argv[sys.argv.index("--order") + 1].split(",")] if "--order" in sys.argv else \
        sorted(lines, key=lambda k: -len(lines[k]))
    segs = []       # 도로 구간 (Nx2)
    cuts = []       # (구간 번호, 점 번호) — 나중에 이 점에서 구간을 나누고 교차로로
    for k in order:
        p = smooth(resample(lines[k]))
        if not segs:
            segs.append(p)
            continue
        dist = np.array([min(nearest(s, q)[1] for s in segs) for q in p])
        new = dist > SHARE
        # 새 구간(연속 run) 추출
        runs, i = [], 0
        while i < len(p):
            if new[i]:
                j = i
                while j + 1 < len(p) and new[j + 1]:
                    j += 1
                runs.append((i, j))
                i = j + 1
            else:
                i += 1
        for i, j in runs:
            if (j - i) < MIN_RUN:
                continue
            run = p[max(i - 1, 0): j + 2].copy()
            # 양 끝이 기존 도로에 붙으면 그 점을 교차로로: 끝점을 기존 도로 위 최근접점으로 스냅
            for end in (0, -1):
                touching = (i > 0) if end == 0 else (j < len(p) - 1)
                if not touching:
                    continue
                best = min(((si, *nearest(s, run[end])) for si, s in enumerate(segs)), key=lambda t: t[2])
                si, pi, _ = best
                run[end] = segs[si][pi]
                cuts.append((si, pi))
            segs.append(run)
            idx = len(segs) - 1
            # 새 run 끝에 붙는 기존 run(같은 선에서 나중에 생길 것)은 다음 루프에서 처리됨
            _ = idx
    # 구간 나누기: 각 구간의 cut 점들을 기준으로 분할
    pieces = []
    for si, s in enumerate(segs):
        cut_idx = sorted({pi for sj, pi in cuts if sj == si and 0 < pi < len(s) - 1})
        bounds = [0] + cut_idx + [len(s) - 1]
        for a, b in zip(bounds, bounds[1:]):
            if b - a >= 2:
                pieces.append(s[a: b + 1])
    # 교차로: 조각 끝점을 MERGE_J 이내끼리 묶는다(연쇄 허용). 묶음 하나 = 노드 하나
    ends = [(pi, e, pieces[pi][e]) for pi in range(len(pieces)) for e in (0, -1)]
    node_of, nodes = {}, []
    for pi, e, pt in ends:
        hit = [ni for ni, mem in enumerate(nodes) if any(math.hypot(*(q - pt)) < MERGE_J for _, _, q in mem)]
        if not hit:
            nodes.append([(pi, e, pt)])
        else:
            keep = hit[0]
            for ni in sorted(hit[1:], reverse=True):
                nodes[keep] += nodes.pop(ni)
            nodes[keep].append((pi, e, pt))
    for ni, mem in enumerate(nodes):
        for pi, e, _ in mem:
            node_of[(pi, e)] = ni
    center = [np.mean([q for _, _, q in mem], axis=0) for mem in nodes]
    edges = {pi: [node_of[(pi, 0)], node_of[(pi, -1)], pieces[pi]] for pi in range(len(pieces))}
    plen = lambda p: float(np.sum(np.hypot(*np.diff(p, axis=0).T)))
    # 양 끝이 같은 노드(작은 고리)·같은 노드 쌍을 잇는 중복 구간 제거(짧은 쪽만 남김)
    for pi in list(edges):
        u, v, p = edges[pi]
        if u == v and plen(p) < 80:
            del edges[pi]
    seen = {}
    for pi in sorted(edges, key=lambda k: plen(edges[k][2])):
        key = tuple(sorted(edges[pi][:2]))
        if key[0] != key[1] and key in seen:
            del edges[pi]
        else:
            seen[key] = pi
    # 차수 2 노드는 이음매 → 두 구간을 하나로
    changed = True
    while changed:
        changed = False
        deg = {}
        for pi, (u, v, _) in edges.items():
            deg[u] = deg.get(u, 0) + 1
            deg[v] = deg.get(v, 0) + 1
        for n2, dg in deg.items():
            if dg != 2:
                continue
            inc = [pi for pi, (u, v, _) in edges.items() if n2 in (u, v)]
            if len(inc) != 2 or inc[0] == inc[1]:
                continue
            a_, b_ = inc
            ua, va, pa = edges[a_]
            ub, vb, pb = edges[b_]
            A = pa if va == n2 else pa[::-1]
            B = pb if ub == n2 else pb[::-1]
            far_a = ua if va == n2 else va
            far_b = vb if ub == n2 else ub
            edges[a_] = [far_a, far_b, np.vstack([A, B[1:]])]
            del edges[b_]
            changed = True
            break
    deg = {}
    for pi, (u, v, _) in edges.items():
        deg[u] = deg.get(u, 0) + 1
        deg[v] = deg.get(v, 0) + 1
    jname = {}
    for n_, dg in sorted(deg.items()):
        if dg >= 3:
            jname[n_] = f"J{len(jname) + 1}"
    jout = {jname[n_]: [round(float(center[n_][0]), 2), round(float(center[n_][1]), 2)] for n_ in jname}
    pieces = []
    for pi, (u, v, p) in edges.items():
        p = p.copy()
        if u in jname:
            p[0] = center[u]
        if v in jname:
            p[-1] = center[v]
        pieces.append(p)
    roads = {}
    n = 0
    for p in pieces:
        if p is None:
            continue
        n += 1
        q = resample(p, 4.0)
        roads[f"r{n}"] = [[round(a, 2), round(b, 2)] for a, b in q]
    json.dump({"junctions": jout, "roads": roads}, open(dst, "w"), indent=1, ensure_ascii=False)
    for name, pts in roads.items():
        L = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:]))
        js = [j for j, c in jout.items() for e in (pts[0], pts[-1]) if math.hypot(e[0] - c[0], e[1] - c[1]) < 0.5]
        print(f"{name}: {L:5.0f} m  ends at {js or '-'}")
    print("junctions:", {k: v for k, v in jout.items()})


if __name__ == "__main__":
    main()
