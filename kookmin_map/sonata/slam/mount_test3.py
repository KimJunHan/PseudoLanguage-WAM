import numpy as np, mount_test as mt, ins_map as M
from scipy.spatial.transform import Rotation as Rot
def T_of(p, r, dx=1.0):
    T = M.load_calib(); T[0, 3] -= dx
    T[:3, :3] = T[:3, :3] @ Rot.from_euler("yx", [p, r], degrees=True).as_matrix(); return T
for r in (-1.5, -2.0):
    v = [round(mt.thickness(T_of(-1.0, r), a), 1) for a in mt.wins]; print(f"pitch -1.0 roll {r:+.1f}", v, "평균", round(np.mean(v), 1), flush=True)
# 시간 오프셋·dx 재확인 (pitch -1, roll -1)
import scipy.spatial
def thick_off(T, a, off):
    P = np.concatenate([M.to_map(mt.nav, s, t, T, off, rmax=25.0)[0] for s, t in mt.scans[a]])
    pos, _ = mt.nav.pose(np.array([t for _, t in mt.scans[a]]) + off)
    dtr, j = scipy.spatial.cKDTree(pos[:, :2]).query(P[:, :2])
    g = (dtr < 6) & (pos[j, 2] - P[:, 2] > 0.4) & (pos[j, 2] - P[:, 2] < 1.4)
    G = P[g]; key = np.floor(G[:, :2]).astype(np.int64); key = key[:, 0] * 100003 + key[:, 1]
    u, inv = np.unique(key, return_inverse=True); th = [np.percentile(G[inv == k, 2], 90) - np.percentile(G[inv == k, 2], 10) for k in range(len(u)) if (inv == k).sum() >= 30]
    return np.median(th) * 100
for off in (-0.05, 0.0, 0.05):
    v = [round(thick_off(T_of(-1.0, -1.0), a, off), 1) for a in mt.wins]; print(f"offset {off*1000:+.0f} ms", v, "평균", round(np.mean(v), 1), flush=True)
for dx in (0.5, 1.5):
    v = [round(mt.thickness(T_of(-1.0, -1.0, dx), a), 1) for a in mt.wins]; print(f"dx {dx:+.1f}", v, "평균", round(np.mean(v), 1), flush=True)
