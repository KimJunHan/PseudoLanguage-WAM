"""ins_map.sweep 확장: 음수 시간 오프셋과 INS x 위치를 2D 로 훑는다."""
import numpy as np, ins_map as M
d = "data"
nav = M.Nav(d); fs, ts = M.scan_list(d); T0 = M.load_calib()
yaw = np.unwrap(np.radians(np.load(f"{d}/nav.npz")["nav"][:, 10]))
best, tb = 0, 0
for a in np.arange(30, 12 * 60 - 40, 10):
    m = (nav.t - nav.t0 >= a) & (nav.t - nav.t0 < a + 40)
    v = np.abs(np.diff(yaw[m])).sum()
    if v > best: best, tb = v, a
sel = np.nonzero((ts - nav.t0 >= tb) & (ts - nav.t0 < tb + 40))[0][::2]
scans = [np.load(fs[i]) for i in sel]
def crisp(T, off):
    P = np.concatenate([M.to_map(nav, s, ts[i], T, off)[0] for s, i in zip(scans, sel)])
    return M.crispness(M.voxel(P, 0.05)) * 100
print("[시간 오프셋 ms] (장착 = 캘리브레이션)")
res = {}
for off in (-0.2, -0.15, -0.1, -0.07, -0.05, -0.03, 0.0, 0.03):
    res[off] = crisp(T0, off); print(f"  {off*1000:6.0f}  {res[off]:.2f} cm", flush=True)
bo = min(res, key=res.get)
print(f"[INS x 위치 dx, 오프셋 {bo*1000:.0f} ms]")
for dx in (-0.5, 0.0, 0.25, 0.5, 0.75, 1.0):
    T = T0.copy(); T[0, 3] -= dx
    print(f"  dx={dx:+.2f}  {crisp(T, bo):.2f} cm", flush=True)
