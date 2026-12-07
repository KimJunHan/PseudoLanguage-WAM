"""T_ins_lidar 장착 각 바이어스 탐색: 라이다 축 기준 pitch/roll/yaw 미세 회전 후보별 다중 스캔 노면 두께."""
import numpy as np, ins_map as M
from scipy.spatial.transform import Rotation as Rot
from scipy.spatial import cKDTree
d = "data"; nav = M.Nav(d); fs, ts = M.scan_list(d); T0 = M.load_calib(); T0[0, 3] -= 1.0
rel = (ts - nav.t0) / 60
wins = [3.0, 10.25, 6.5, 1.5]
scans = {a: [(np.load(fs[i]), ts[i]) for i in np.nonzero((rel >= a) & (rel < a + 20 / 60))[0][::2]] for a in wins}

def thickness(T, a):
    P = np.concatenate([M.to_map(nav, s, t, T, 0.0, rmax=25.0)[0] for s, t in scans[a]])
    pos, _ = nav.pose(np.array([t for _, t in scans[a]]))
    dtr, j = cKDTree(pos[:, :2]).query(P[:, :2])
    g = (dtr < 6) & (pos[j, 2] - P[:, 2] > 0.4) & (pos[j, 2] - P[:, 2] < 1.4)
    G = P[g]; key = np.floor(G[:, :2]).astype(np.int64); key = key[:, 0] * 100003 + key[:, 1]
    u, inv = np.unique(key, return_inverse=True); th = []
    for k in range(len(u)):
        z = G[inv == k, 2]
        if len(z) >= 30: th.append(np.percentile(z, 90) - np.percentile(z, 10))
    return np.median(th) * 100

def Tm(axis, deg):
    T = T0.copy(); R = Rot.from_euler(axis, deg, degrees=True).as_matrix()   # 라이다 프레임에서 먼저 회전
    T[:3, :3] = T0[:3, :3] @ R; return T
if __name__ == "__main__":
  base = [round(thickness(T0, a), 1) for a in wins]
  print("기준", base, "평균", round(np.mean(base), 1), flush=True)
  for axis, label in (("y", "pitch"), ("x", "roll"), ("z", "yaw")):
      for deg in (-2, -1, -0.5, 0.5, 1, 2):
          r = [round(thickness(Tm(axis, deg), a), 1) for a in wins]
          print(f"{label} {deg:+.1f}°", r, "평균", round(np.mean(r), 1), flush=True)
