"""주차장 통로(drivable 폴리곤) → 중심선 그래프 (networkx MultiGraph, 좌표 = 입력 폴리곤 좌표계).
래스터화 → 닫힘(작은 틈)·열림(차폭보다 좁은 곳 제거) → skeletonize → 분기·끝점 노드, 화소 경로 엣지
→ 짧은 가지(spur) 반복 제거 → 차수 2 노드 병합 → 폴리라인 평활(끝점 고정).
  build(polys, cell=0.2, min_width=2.4, spur=6.0, smooth=2.0) -> G   (노드 속성 xy, 엣지 속성 pts (N,2))"""
import numpy as np, cv2, networkx as nx
from skimage.morphology import skeletonize
from scipy import ndimage as ndi
from scipy.ndimage import gaussian_filter1d

def _raster(polys, cell):
    b = np.array([p.bounds for p in polys]); x0, y0 = b[:, 0].min() - 2, b[:, 1].min() - 2; x1, y1 = b[:, 2].max() + 2, b[:, 3].max() + 2
    W, H = int((x1 - x0) / cell) + 1, int((y1 - y0) / cell) + 1; m = np.zeros((H, W), np.uint8)
    f = lambda c: ((np.asarray(c)[:, :2] - [x0, y0]) / cell).astype(np.int32)
    for p in polys:
        cv2.fillPoly(m, [f(p.exterior.coords)], 1)
        for h in p.interiors: cv2.fillPoly(m, [f(h.coords)], 0)
    return m.astype(bool), x0, y0

def _resample(P, step):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    if d[-1] < 1e-6: return P[[0, -1]]
    s = np.linspace(0, d[-1], max(2, int(np.ceil(d[-1] / step)) + 1)); return np.c_[np.interp(s, d, P[:, 0]), np.interp(s, d, P[:, 1])]

def build(polys, cell=0.2, min_width=2.4, spur=8.0, smooth=2.0, close=1.0, merge=4.0):
    m, x0, y0 = _raster(polys, cell)
    disk = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(r / cell) + 1,) * 2)
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, disk(close)); m = cv2.morphologyEx(m, cv2.MORPH_OPEN, disk(min_width / 2)).astype(bool)
    sk = skeletonize(m); K = np.ones((3, 3), int); nb = ndi.convolve(sk.astype(int), K, mode="constant") - 1
    isnode = sk & (nb != 2); lab, nn = ndi.label(isnode, K)
    xy = lambda r, c: np.c_[x0 + (np.asarray(c) + 0.5) * cell, y0 + (np.asarray(r) + 0.5) * cell]
    G = nx.MultiGraph()
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        rr, cc = np.nonzero(lab[sl] == i); G.add_node(i, xy=xy(rr + sl[0].start, cc + sl[1].start).mean(0))
    H, W = sk.shape; seen = np.zeros_like(sk)
    nbrs = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    for r, c in zip(*np.nonzero(isnode)):
        a = lab[r, c]
        for dr, dc in nbrs:
            r1, c1 = r + dr, c + dc
            if not (0 <= r1 < H and 0 <= c1 < W) or not sk[r1, c1] or isnode[r1, c1] or seen[r1, c1]: continue
            path = [(r, c), (r1, c1)]; seen[r1, c1] = True; pr, pc = r1, c1; end = None
            while end is None:
                nxt = None
                for er, ec in nbrs:
                    r2, c2 = pr + er, pc + ec
                    if not (0 <= r2 < H and 0 <= c2 < W) or not sk[r2, c2] or (r2, c2) == path[-2]: continue
                    if isnode[r2, c2]:
                        if lab[r2, c2] != a or len(path) > 3: end = lab[r2, c2]; path.append((r2, c2)); break
                        continue
                    if not seen[r2, c2]: nxt = (r2, c2); break
                if end is None:
                    if nxt is None: break
                    seen[nxt] = True; path.append(nxt); pr, pc = nxt
            if end is None: continue
            P = xy(*np.array(path).T); P[0], P[-1] = G.nodes[a]["xy"], G.nodes[end]["xy"]
            if a == end and len(P) < 10: continue
            G.add_edge(a, end, pts=P)
    L = lambda e: float(np.sum(np.linalg.norm(np.diff(G.edges[e]["pts"], axis=0), axis=1)))
    changed = True
    while changed:
        changed = False
        for e in list(G.edges(keys=True)):
            u, v, _ = e
            if e not in G.edges: continue
            if (G.degree(u) == 1 or G.degree(v) == 1) and u != v and L(e) < spur and G.degree(u) + G.degree(v) > 2:
                G.remove_edge(*e); changed = True
        G.remove_nodes_from([n for n in list(G.nodes) if G.degree(n) == 0])
        for n in list(G.nodes):                                  # 차수 2 병합
            if n in G and G.degree(n) == 2 and G.number_of_edges(n, n) == 0:
                (u1, w1, k1), (u2, w2, k2) = list(G.edges(n, keys=True))
                p1 = G.edges[u1, w1, k1]["pts"]; p2 = G.edges[u2, w2, k2]["pts"]
                p1 = p1 if np.allclose(p1[-1], G.nodes[n]["xy"]) else p1[::-1]; p2 = p2 if np.allclose(p2[0], G.nodes[n]["xy"]) else p2[::-1]
                o1, o2 = w1 if w1 != n else u1, w2 if w2 != n else u2
                G.remove_node(n); G.add_edge(o1, o2, pts=np.vstack([p1, p2[1:]])); changed = True
    # 가까운 교차점 쌍(엣지 < merge m) 합치기: v 를 u 로, 두 점의 중점에
    changed = True
    while changed:
        changed = False
        for u, v, k in list(G.edges(keys=True)):
            if u == v or L((u, v, k)) >= merge or G.degree(u) < 3 or G.degree(v) < 3: continue
            mid = (G.nodes[u]["xy"] + G.nodes[v]["xy"]) / 2; G.remove_edge(u, v, k)
            for a_, b_, k_, dat in list(G.edges(v, keys=True, data=True)):
                o = b_ if a_ == v else a_; P = dat["pts"]; P = P if np.allclose(P[0], G.nodes[v]["xy"]) else P[::-1]
                G.add_edge(u, u if o == v else o, pts=np.vstack([mid, P[1:]]))
            for a_, b_, k_, dat in list(G.edges(u, keys=True, data=True)):
                P = dat["pts"]; 
                if np.allclose(P[0], G.nodes[u]["xy"]): P[0] = mid
                if np.allclose(P[-1], G.nodes[u]["xy"]): P[-1] = mid
            G.remove_node(v); G.nodes[u]["xy"] = mid; changed = True; break
    G.remove_edges_from([(u, v, k) for u, v, k in list(G.edges(keys=True)) if u == v])
    for e in G.edges(keys=True):
        u, v, _ = e; P = G.edges[e]["pts"]
        if not np.allclose(P[0], G.nodes[u]["xy"]): P = P[::-1]
        R = _resample(P, 0.5)
        if len(R) > 6:
            S = gaussian_filter1d(R, smooth / 0.5, axis=0, mode="nearest"); w = np.clip(np.minimum(np.arange(len(R)), np.arange(len(R))[::-1]) / 6, 0, 1)[:, None]
            R = w * S + (1 - w) * R
        G.edges[e]["pts"] = R; G.edges[e]["u"] = u
    return G

def split_edge_at(G, X, Y, nid):
    """점 (X,Y) 에 가장 가까운 엣지 위치에 새 노드 nid 를 넣고 엣지를 둘로 나눔. 반환: 거리"""
    best = None
    for e in G.edges(keys=True):
        P = G.edges[e]["pts"]; d = np.hypot(P[:, 0] - X, P[:, 1] - Y); i = int(d.argmin())
        if best is None or d[i] < best[0]: best = (d[i], e, i)
    d, (u, v, k), i = best; P = G.edges[u, v, k]["pts"]; uu = G.edges[u, v, k]["u"]; vv = v if uu == u else u
    if i == 0: return d, uu
    if i == len(P) - 1: return d, vv
    G.remove_edge(u, v, k); G.add_node(nid, xy=P[i].copy())
    G.add_edge(uu, nid, pts=P[:i + 1], u=uu); G.add_edge(nid, vv, pts=P[i:], u=nid); return d, nid
