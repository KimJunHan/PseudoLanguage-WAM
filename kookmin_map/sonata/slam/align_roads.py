"""INS 궤적(RTK fixed 지상 구간) 대 기존 도로 중심선(map/lanelet2/roads.json) 정합 분석.

도로마다 궤적 점의 부호 있는 횡방향 오프셋(도로 점 순서 기준 오른쪽 +)을 재고, 주행 방향(정/역)별로
"차로 중심 = 중심선에서 LANE_W/2 오른쪽" 가정과의 잔차를 낸다. 잔차가 크면 중심선을 그만큼 옮겨야 한다.
    .venv/bin/python align_roads.py data ../map/lanelet2/roads.json out/align
출력: out/align/residuals.csv(도로, 방향, 구간거리, 잔차), summary.txt, preview.png(궤적을 잔차로 색칠)
"""
import json, os, sys
import numpy as np
import ins_map as M

LANE_W = 3.5
d, roads_json, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
nav = M.Nav(d)
rel = (nav.t - nav.t0) / 60
ok = np.zeros(len(nav.t), bool)
for a, b in M.GROUND_WINDOWS_MIN:
    ok |= (rel >= a) & (rel < b)
ok &= nav.status == 4
P = nav.pos[ok][:, :2]; T = nav.t[ok]
# 1 m 간격으로 솎기
keep = [0]
for i in range(1, len(P)):
    if np.hypot(*(P[i] - P[keep[-1]])) >= 1.0:
        keep.append(i)
P = P[keep]; T = T[keep]
head = np.gradient(P, axis=0); head /= np.linalg.norm(head, axis=1, keepdims=True)
print(f"궤적 점 {len(P)} (1 m 간격, RTK fixed)")

R = json.load(open(roads_json))["roads"]
rows = []
best = np.full(len(P), np.inf); binfo = [None] * len(P)
for name, pts in R.items():
    c = M.np.asarray(pts, float)
    c = np.asarray(__import__("importlib").import_module("ins_map").np.c_[c[:, 0], c[:, 1]])
    # 2 m 재표본
    seg = np.hypot(*np.diff(c, axis=0).T); s = np.r_[0, np.cumsum(seg)]
    n = max(2, int(s[-1] / 2) + 1); t = np.linspace(0, s[-1], n)
    c = np.c_[np.interp(t, s, c[:, 0]), np.interp(t, s, c[:, 1])]
    dirs = np.gradient(c, axis=0); dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    # 각 궤적점 → 최근접 중심선 점
    from scipy.spatial import cKDTree
    dist, idx = cKDTree(c).query(P)
    for i in np.flatnonzero(dist < 8.0):
        if dist[i] < best[i]:
            dv = P[i] - c[idx[i]]
            right = np.array([dirs[idx[i], 1], -dirs[idx[i], 0]])
            off = float(dv @ right)
            fwd = float(head[i] @ dirs[idx[i]]) > 0
            best[i] = dist[i]; binfo[i] = (name, "fwd" if fwd else "bwd", t[idx[i]], off)
for i, b in enumerate(binfo):
    if b:
        name, dr, st, off = b
        exp = LANE_W / 2 if dr == "fwd" else -LANE_W / 2
        rows.append((name, dr, st, off, off - exp, P[i, 0], P[i, 1]))
rows.sort()
with open(f"{out}/residuals.csv", "w") as f:
    f.write("road,dir,station,offset,residual,x,y\n")
    f.writelines(f"{r[0]},{r[1]},{r[2]:.1f},{r[3]:.2f},{r[4]:.2f},{r[5]:.2f},{r[6]:.2f}\n" for r in rows)
A = np.array([(r[3], r[4]) for r in rows]); names = np.array([r[0] for r in rows]); dirs_ = np.array([r[1] for r in rows])
lines = []
for name in R:
    for dr in ("fwd", "bwd"):
        m = (names == name) & (dirs_ == dr)
        if m.sum() < 5: continue
        o = A[m, 0]; res = A[m, 1]
        lines.append(f"{name:4s} {dr}  n={m.sum():4d}  오프셋 중앙값 {np.median(o):+6.2f} m  잔차 중앙값 {np.median(res):+6.2f}  "
                     f"잔차 p10/p90 {np.percentile(res,10):+6.2f}/{np.percentile(res,90):+6.2f}")
    mf = (names == name) & (dirs_ == "fwd"); mb = (names == name) & (dirs_ == "bwd")
    if mf.sum() >= 5 and mb.sum() >= 5:
        lines.append(f"     → 실제 양방향 주행선 간격 {np.median(A[mf,0]) - np.median(A[mb,0]):.2f} m (현재 차로폭 가정 {LANE_W}),"
                     f" 중심선 보정량 {(np.median(A[mf,0]) + np.median(A[mb,0]))/2:+.2f} m")
unmatched = int(np.isinf(best).sum())
lines.append(f"도로에서 8 m 이상 떨어진 궤적 점: {unmatched} / {len(P)}")
open(f"{out}/summary.txt", "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
# preview: 정사영상 위에 궤적을 잔차로 색칠 (파랑 -2 … 빨강 +2), 미매칭은 자홍
import subprocess
from PIL import Image, ImageDraw
x0, y0, x1, y1, r = 440, 660, 1005, 1015, 0.4
X_OFF, Y_OFF = M.X_OFF, M.Y_OFF
tmp = f"{out}/base.png"
subprocess.run(["gdal_translate", "-q", "-projwin", str(x0 + X_OFF), str(y1 + Y_OFF), str(x1 + X_OFF), str(y0 + Y_OFF),
                "-tr", str(r), str(r), "-of", "PNG", "/home/user/sv/sonata/map/kookmin_ortho_5186.tif", tmp], check=True)
im = Image.open(tmp).convert("RGB"); dr_ = ImageDraw.Draw(im)
for name, pts in R.items():
    dr_.line([((x - x0) / r, (y1 - y) / r) for x, y in pts], fill=(255, 220, 0), width=2)
for i in range(len(P)):
    px, py = (P[i, 0] - x0) / r, (y1 - P[i, 1]) / r
    if binfo[i] is None:
        col = (255, 0, 255)
    else:
        v = np.clip(binfo[i][3] - (LANE_W / 2 if binfo[i][1] == "fwd" else -LANE_W / 2), -2, 2) / 2
        col = (int(128 + 127 * v), int(255 - 255 * abs(v)), int(128 - 127 * v))
    dr_.ellipse([px - 2, py - 2, px + 2, py + 2], fill=col)
im.save(f"{out}/preview.png"); os.remove(tmp)
for e in (tmp + ".aux.xml",):
    os.path.exists(e) and os.remove(e)
