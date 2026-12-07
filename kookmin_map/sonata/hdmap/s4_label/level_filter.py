"""지하주차장 라벨 점군을 '차량이 주행한 층' 하나로 정리한다.
  - 바닥 기준 높이: 라이다 궤적 z − 센서 높이(지면 점에서 추정)로 시작해, 그 근처(±0.4 m) 지면·저물체 점의 1 m 셀 중앙값으로 바닥 격자를 만들고 빈 셀은 가장 가까운 값으로 채움
  - 바닥 −below ~ +ceiling 밖의 점은 버림 (아래층·유령 층, 천장·배관)
  - 클래스 재부여(바닥 기준 높이 h): |h|≤tol → 지면(1, 기존 노면표시 2 는 유지), tol<h<0.5 → 저물체(3), 0.5≤h → 물체(4)
    (Patchwork++ 가 경사진 실내 바닥을 저물체로 많이 분류하고, 천장 아래라 '높은 구조물' 은 의미가 없음)
  sonata/slam/.venv/bin/python level_filter.py IN.las TRAJ_5186.tum levels.json OUT.las [--below 0.6 --ceiling 2.3 --tol 0.12]"""
import sys, json, argparse, numpy as np, laspy
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
ap = argparse.ArgumentParser(); ap.add_argument("las"); ap.add_argument("traj"); ap.add_argument("levels"); ap.add_argument("out")
ap.add_argument("--below", type=float, default=0.6); ap.add_argument("--ceiling", type=float, default=2.3); ap.add_argument("--tol", type=float, default=0.12)
ap.add_argument("--cell", type=float, default=1.0); ap.add_argument("--rmax", type=float, default=25.0)
a = ap.parse_args()
las = laspy.read(a.las); x, y, z, c = np.asarray(las.x), np.asarray(las.y), np.asarray(las.z), np.asarray(las.classification).copy()
T = np.loadtxt(a.traj); U = json.load(open(a.levels))["underground"]
um = np.zeros(len(T), bool)
for u0, u1 in U: um |= (T[:, 0] >= u0) & (T[:, 0] <= u1)
Tu = T[um]; kd = cKDTree(Tu[:, 1:3])
X_OFF, Y_OFF = 199000.0, 556000.0   # LAS 는 실제 5186, 궤적은 축소 좌표
xs, ys = x - X_OFF, y - Y_OFF
# 1) 궤적 기반 초기 바닥: 최근접 궤적 6점의 거리 가중 z − 센서 높이
dist, idx = kd.query(np.c_[xs, ys], k=6, distance_upper_bound=a.rmax)
ok = np.isfinite(dist[:, 0]); w = np.where(np.isfinite(dist), 1.0 / np.maximum(dist, 0.5), 0); idx = np.where(np.isfinite(dist), idx, 0)
zt = np.full(len(x), np.nan); zt[ok] = (w[ok] * Tu[idx[ok], 3]).sum(1) / w[ok].sum(1)
near = ok & (dist[:, 0] < 3.0) & ((c == 1) | (c == 2) | (c == 3))
hs = np.median(zt[near] - z[near]); hs = float(np.median((zt - z)[near][np.abs((zt - z)[near] - hs) < 0.5]))
print(f"센서 높이 추정 {hs:.2f} m (궤적 3 m 이내 지면·저물체 점)")
f0 = zt - hs
# 2) 바닥 격자: 초기 바닥 ±0.4 m 안의 지면·저물체 점 1 m 셀 중앙값
x0, y0 = x.min(), y.min(); ix = ((x - x0) / a.cell).astype(np.int32); iy = ((y - y0) / a.cell).astype(np.int32); W, H = ix.max() + 1, iy.max() + 1
cand = ok & ((c == 1) | (c == 2) | (c == 3)) & (np.abs(z - f0) < 0.4)
key = iy[cand] * W + ix[cand]; zz = z[cand]; o = np.argsort(key, kind="stable"); key, zz = key[o], zz[o]
uk, st = np.unique(key, return_index=True); en = np.r_[st[1:], len(key)]
grid = np.full(H * W, np.nan, np.float32); cntc = np.zeros(H * W, np.int32)
for k_, s_, e_ in zip(uk, st, en):
    if e_ - s_ >= 5: grid[k_] = np.median(zz[s_:e_]); cntc[k_] = e_ - s_
grid = grid.reshape(H, W); hasg = np.isfinite(grid)
print(f"바닥 셀 {int(hasg.sum()):,} / 점이 있는 셀 {len(np.unique(iy * W + ix)):,}")
_, (ri, ci) = ndi.distance_transform_edt(~hasg, return_indices=True); gridf = grid[ri, ci]
dcell = ndi.distance_transform_edt(~hasg) * a.cell
fl = gridf[iy, ix]; h = z - fl
keep = ok & (dcell[iy, ix] < 15.0) & (h > -a.below) & (h < a.ceiling)
print(f"남김 {int(keep.sum()):,} / {len(z):,}  (아래층·유령 {int((ok & (h <= -a.below)).sum()):,}, 천장 {int((ok & (h >= a.ceiling)).sum()):,}, 궤적에서 먼 점 {int((~ok | (dcell[iy, ix] >= 15)).sum()):,})")
nc = np.where(np.abs(h) <= a.tol, np.where(c == 2, 2, 1), np.where(h < 0.5, 3, 4)).astype(np.uint8)
nc[(h < -a.tol)] = 1   # 바닥보다 약간 낮은 점(배수구·경사 오차)은 지면
out = laspy.LasData(las.header); out.points = las.points[keep]; out.classification = nc[keep]
out.write(a.out)
names = {1: "ground", 2: "marking", 3: "low", 4: "object"}; st_ = {names[k]: int((nc[keep] == k).sum()) for k in names}
json.dump(dict(sensor_height=hs, kept=int(keep.sum()), total=int(len(z)), classes=st_, below=a.below, ceiling=a.ceiling, tol=a.tol), open(a.out.replace(".las", "_stats.json"), "w"), indent=1)
np.savez_compressed(a.out.replace(".las", "_floor.npz"), x0=x0, y0=y0, cell=a.cell, floor=gridf.astype(np.float32), observed=hasg)
print("saved", a.out, st_)
