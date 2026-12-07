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
def crisp(T, off=0.0):
    P = np.concatenate([M.to_map(nav, s, ts[i], T, off)[0] for s, i in zip(scans, sel)])
    return M.crispness(M.voxel(P, 0.05)) * 100
print("[INS x 위치 dx]")
res = {}
for dx in (1.0, 1.5, 2.0, 2.5, 3.0, 4.0):
    T = T0.copy(); T[0, 3] -= dx; res[dx] = crisp(T); print(f"  dx={dx:+.2f}  {res[dx]:.2f} cm", flush=True)
bx = min(res, key=res.get)
print(f"[INS y 위치 dy, dx={bx}]")
for dy in (-0.5, -0.25, 0.0, 0.25, 0.5):
    T = T0.copy(); T[0, 3] -= bx; T[1, 3] -= dy; print(f"  dy={dy:+.2f}  {crisp(T):.2f} cm", flush=True)
