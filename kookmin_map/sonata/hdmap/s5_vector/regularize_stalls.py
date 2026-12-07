"""주차면 정렬: parking_layers.py 의 칸은 통로 가장자리(울퉁불퉁) 변마다 따로 놓여 각도·간격이 들쭉날쭉하다.
  1) 칸 장축 = 가장 가까운 통로 가장자리에 수직 (--drivable). 그 방향이 격자(장축 각도 히스토그램 봉우리)에서 8° 이내면 격자로 맞춤
     → 본관은 반듯한 격자, 각도가 다른 별관은 자기 통로에 맞춰짐
  2) 같은 방향·같은 깊이(장축 방향 투영 차 < 1.2 m)·이웃(줄 방향 간격 < 3.3 m) 칸 → 한 줄. 줄 깊이 = 중앙값(일직선)
  3) 줄 안 연속 구간(틈 > 1.6 칸 폭이면 끊음)마다 가운데 맞춰 stall_w 간격으로 다시 배치
  sonata/slam/.venv/bin/python regularize_stalls.py IN_parking.gpkg OUT_parking.gpkg --drivable aisle.gpkg [--stall_w 2.5 --stall_l 5.0]
  4) 통로와 20% 넘게 겹치는 칸·서로 겹치는 칸(짧은 줄 쪽)·3 칸 미만 외딴 묶음 제거
  줄 하나의 모든 칸은 같은 2.5 m 격자 위(틈이 있어도 칸 경계가 일직선). 출력 칸에 row, run, inward_deg(통로 → 안쪽 방향) 기록
다른 레이어는 그대로 복사."""
import argparse, numpy as np, geopandas as gpd, pyogrio
from shapely.geometry import Polygon
ap = argparse.ArgumentParser(); ap.add_argument("inp"); ap.add_argument("out")
ap.add_argument("--stall_w", type=float, default=2.5); ap.add_argument("--stall_l", type=float, default=5.0)
ap.add_argument("--snap", type=float, default=25.0); ap.add_argument("--drivable", help="통로 gpkg (drivable 레이어): 정렬 뒤 통로 침범 칸 제거"); ap.add_argument("--min_peak", type=int, default=12)
ap.add_argument("--min_run", type=int, default=3, help="이보다 적게 이어진 칸 묶음(외딴 1–2 칸)은 버림")
a = ap.parse_args()
st = gpd.read_file(a.inp, layer="parking_stall")
C, TH = [], []
for g in st.geometry:
    P = np.array(g.minimum_rotated_rectangle.exterior.coords)[:4]; e = [P[1] - P[0], P[2] - P[1]]; L = max(e, key=np.linalg.norm)
    C.append(P.mean(0)); TH.append(np.degrees(np.arctan2(L[1], L[0])) % 180)
C, TH = np.array(C), np.array(TH)
# 1) 격자 방향 봉우리 (mod 90, 1° 빈, ±2° 평활)
h, _ = np.histogram(TH % 90, bins=90, range=(0, 90)); hs = sum(np.roll(h, k) for k in range(-2, 3))
peaks = [i + 0.5 for i in range(90) if hs[i] == max(hs[(i + k) % 90] for k in range(-6, 7)) and h[max(0, i - 2):i + 3].sum() >= a.min_peak]
print("격자 방향(mod 90):", [round(p, 1) for p in peaks])
def snapped(t):
    best = min(((p + k * 90) for p in peaks for k in range(-1, 3)), key=lambda q: abs((t - q + 90) % 180 - 90), default=t)
    return best % 180 if abs((t - best + 90) % 180 - 90) <= a.snap else t
if a.drivable:   # 칸 장축 = 가장 가까운 통로 가장자리(단순화 1.5 m, ≥4 m 변)에 수직; 그 변이 격자에서 8° 이내면 격자로
    from shapely.geometry import LineString, Point
    _d = gpd.read_file(a.drivable, layer="drivable").to_crs(st.crs).geometry.union_all()
    _rings = [g.exterior for g in getattr(_d, "geoms", [_d])] + [h for g in getattr(_d, "geoms", [_d]) for h in g.interiors]
    SEG = []
    for rg in _rings:
        q = np.asarray(rg.simplify(1.5).coords)
        for p0, p1 in zip(q[:-1], q[1:]):
            if np.linalg.norm(p1 - p0) >= 4.0: SEG.append((LineString([p0, p1]), np.degrees(np.arctan2(*(p1 - p0)[::-1])) % 180))
    snap0 = a.snap; a.snap = 8.0
    def edge_axis(i):
        sg, ang = min(SEG, key=lambda z: z[0].distance(Point(C[i])))
        return snapped((ang + 90) % 180)
    TH = np.array([edge_axis(i) for i in range(len(C))])
else:
    TH = np.array([snapped(t) for t in TH])                    # 칸마다 먼저 격자 방향으로
# 2) 줄 묶기 (union-find): 같은 방향(5° 이내), 깊이 차 < 1.5, 줄 방향 거리 < 3.5
n = len(C); par = list(range(n))
def f(i):
    while par[i] != i: par[i] = par[par[i]]; i = par[i]
    return i
for i in range(n):
    for j in range(i + 1, n):
        if abs((TH[i] - TH[j] + 90) % 180 - 90) > 5: continue
        u = np.array([np.cos(np.radians(TH[i])), np.sin(np.radians(TH[i]))]); r = np.array([-u[1], u[0]]); d = C[j] - C[i]
        if abs(d @ u) < 1.5 and abs(d @ r) < 3.5: par[f(i)] = f(j)
rows = {}
for i in range(n): rows.setdefault(f(i), []).append(i)
newC, newTH, moved = C.copy(), TH.copy(), []
ROWS = []; ROW_OF = np.zeros(n, int); RUN_OF = np.zeros(n, int); nrun = 0
for idx in rows.values():
    idx = np.array(idx); t0 = np.degrees(np.angle(np.exp(2j * np.radians(TH[idx])).mean())) / 2 % 180   # 축 평균(180° 주기)
    t = snapped(t0); u = np.array([np.cos(np.radians(t)), np.sin(np.radians(t))]); r = np.array([-u[1], u[0]])
    o = C[idx].mean(0); pa = (C[idx] - o) @ u; pr = (C[idx] - o) @ r; depth = np.median(pa)
    order = np.argsort(pr); runs, cur = [], [order[0]]
    rid = len(ROWS); ROWS.append(idx)
    for k in order[1:]:
        if pr[k] - pr[cur[-1]] > 1.6 * a.stall_w: runs.append(cur); cur = [k]
        else: cur.append(k)
    runs.append(cur)
    big = max(runs, key=len); phase = (pr[big].mean() - (len(big) - 1) / 2 * a.stall_w) % a.stall_w   # 줄 전체가 같은 2.5 m 격자
    for run in runs:
        m = len(run); mid = pr[run].mean(); st0 = mid - (m - 1) / 2 * a.stall_w
        mid = phase + a.stall_w * round((st0 - phase) / a.stall_w) + (m - 1) / 2 * a.stall_w
        ROW_OF[idx[run]] = rid; RUN_OF[idx[run]] = nrun; nrun += 1
        for q, k in enumerate(run):
            p = o + u * depth + r * (mid + (q - (m - 1) / 2) * a.stall_w); moved.append(np.linalg.norm(p - C[idx[k]]))
            newC[idx[k]] = p; newTH[idx[k]] = t
def rect(c, t):
    u = np.array([np.cos(np.radians(t)), np.sin(np.radians(t))]); r = np.array([-u[1], u[0]]); hl, hw = a.stall_l / 2, a.stall_w / 2
    return Polygon([c + u * hl + r * hw, c - u * hl + r * hw, c - u * hl - r * hw, c + u * hl - r * hw])
out = st.copy(); out["geometry"] = [rect(c, t) for c, t in zip(newC, newTH)]
dth = np.abs((newTH - TH + 90) % 180 - 90); mv = np.array(moved)
print(f"칸 {n}, 줄 {len(rows)}; 각도 변화 중앙값 {np.median(dth):.1f}° 최대 {dth.max():.1f}°, 위치 이동 중앙값 {np.median(mv):.2f} m 최대 {mv.max():.2f} m")
# 겹침 정리: 긴 줄의 칸 우선, 이미 받은 칸과 10% 넘게 겹치면 버림
from shapely.strtree import STRtree
rowsize = np.zeros(n, int)
for idx in rows.values(): rowsize[idx] = len(idx)
G = list(out.geometry); keep, acc = [], []
for i in sorted(range(n), key=lambda i: -rowsize[i]):
    if any(G[i].intersection(h).area > 0.1 * G[i].area for h in acc if h.distance(G[i]) < 0.01): continue
    keep.append(i); acc.append(G[i])
drv = gpd.read_file(a.drivable, layer="drivable").to_crs(st.crs).geometry.union_all() if a.drivable else None
if drv is not None:                                            # 정렬로 통로 안에 들어간 칸 빼기
    inside = [i for i in keep if G[i].intersection(drv).area > 0.2 * G[i].area]; keep = [i for i in keep if i not in set(inside)]
    print(f"통로와 20% 넘게 겹쳐 뺀 칸 {len(inside)}")
# 줄마다 안쪽(통로에서 먼 쪽) 방향: 칸 축 각도 newTH 를 안쪽을 향하게 (0–360°)
INW = newTH.copy()
for rid, idx in enumerate(ROWS):
    if drv is None: continue
    u = np.array([np.cos(np.radians(newTH[idx[0]])), np.sin(np.radians(newTH[idx[0]]))])
    from shapely.geometry import Point as _P
    sc = sum(drv.distance(_P(*(newC[i] + u * a.stall_l / 2))) - drv.distance(_P(*(newC[i] - u * a.stall_l / 2))) for i in idx)
    INW[idx] = newTH[idx] + (0 if sc >= 0 else 180)
# 외딴 칸 묶음 버리기: 남은 칸을 (줄, 연속 구간)으로 다시 세어 min_run 미만이면 제외
keep = sorted(keep); ks = set(keep); small = 0
for r_ in set(RUN_OF[keep]):
    mem = [i for i in keep if RUN_OF[i] == r_]
    u = np.array([np.cos(np.radians(newTH[mem[0]])), np.sin(np.radians(newTH[mem[0]]))]); rr = np.array([-u[1], u[0]])
    mem = sorted(mem, key=lambda i: newC[i] @ rr); chunks, cur = [], [mem[0]]
    for i in mem[1:]:
        if (newC[i] - newC[cur[-1]]) @ rr > 1.2 * a.stall_w: chunks.append(cur); cur = [i]
        else: cur.append(i)
    chunks.append(cur)
    for ci, ch in enumerate(chunks):
        if len(ch) < a.min_run: ks -= set(ch); small += len(ch)
        for i in ch: RUN_OF[i] = r_ * 100 + ci
keep = sorted(ks); print(f"{a.min_run} 칸 미만 외딴 묶음에서 뺀 칸 {small}")
out["row"] = ROW_OF; out["run"] = RUN_OF; out["inward_deg"] = np.round(INW % 360, 3)
out = out.iloc[sorted(keep)].reset_index(drop=True)
print(f"최종 {len(out)} 칸 (처음 {n})")
for lyr in pyogrio.list_layers(a.inp)[:, 0]:
    (out if lyr == "parking_stall" else gpd.read_file(a.inp, layer=lyr)).to_file(a.out, layer=lyr, driver="GPKG")
print("saved", a.out)
