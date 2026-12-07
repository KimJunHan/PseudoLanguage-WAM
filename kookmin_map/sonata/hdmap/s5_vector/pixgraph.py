"""skeleton 픽셀 그래프 → polyline 추적 (vectorize / vectorize2 공용)."""
import numpy as np
def trace(skel):
    """skeleton 픽셀 그래프를 분기점에서 끊어 polyline 들로 추적."""
    H_, W_ = skel.shape; pts = np.argwhere(skel); idx = {tuple(p): i for i, p in enumerate(pts)}
    nb = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    deg = np.zeros(len(pts), int); adj = [[] for _ in pts]
    for i, (r, cc) in enumerate(pts):
        for dr, dc in nb:
            j = idx.get((r + dr, cc + dc))
            if j is not None: adj[i].append(j)
        deg[i] = len(adj[i])
    used = np.zeros(len(pts), bool); lines = []
    ends = [i for i in range(len(pts)) if deg[i] != 2]
    def walk(s, nxt):
        line = [s]; prev, cur = s, nxt
        while True:
            line.append(cur)
            if deg[cur] != 2: break
            n2 = [j for j in adj[cur] if j != prev]
            if not n2: break
            prev, cur = cur, n2[0]
            if cur == s: break
        return line
    visited_edges = set()
    for s in ends:
        for n in adj[s]:
            if (s, n) in visited_edges: continue
            line = walk(s, n)
            for u, v in zip(line[:-1], line[1:]): visited_edges.add((u, v)); visited_edges.add((v, u))
            if len(line) >= 2: lines.append(pts[line])
    # 남은 순수 고리(모두 deg 2)
    for i in range(len(pts)):
        if deg[i] == 2 and not any((i, j) in visited_edges for j in adj[i]):
            line = walk(i, adj[i][0])
            for u, v in zip(line[:-1], line[1:]): visited_edges.add((u, v)); visited_edges.add((v, u))
            if len(line) >= 2: lines.append(pts[line])
    return lines
