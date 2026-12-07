"""INS 자세 규약 검증: 경사가 큰 구간에서 roll/pitch 부호·오일러 순서 후보별로 여러 스캔을 합친 노면 두께를 비교."""
import numpy as np, ins_map as M
from scipy.spatial.transform import Rotation as Rot, Slerp
d = "data"
n = np.load(f"{d}/nav.npz")["nav"]
nav = M.Nav(d); fs, ts = M.scan_list(d); T0 = M.load_calib(); T0[0, 3] -= 1.0
rel = (ts - nav.t0) / 60
pitch = n[:, 9]; roll = n[:, 8]
# 지상 구간에서 |pitch| 큰 20 s 창 3개 + 평지 1개
cand = []
for a in np.arange(0.5, 12.0, 0.25):
    m = (rel >= a) & (rel < a + 20 / 60)
    mi = (nav.t - nav.t0) / 60; mm = (mi >= a) & (mi < a + 20 / 60)
    cand.append((abs(pitch[mm]).mean(), abs(roll[mm]).mean(), a))
cand.sort(reverse=True)
wins = [cand[0], cand[len(cand) // 2], cand[-1]]
print("창(분, |pitch| 평균, |roll| 평균):", [(round(w[2], 2), round(w[0], 1), round(w[1], 1)) for w in wins])

def make_nav(sp, sr, order):
    class N2(M.Nav):
        def __init__(s, d):
            s.t = nav.t; s.t0 = nav.t0; s.pos = nav.pos; s.status = nav.status
            e = n[:, [10, 9, 8]].copy(); e[:, 1] *= sp; e[:, 2] *= sr
            if order == "ZYX": rb = Rot.from_euler("ZYX", e, degrees=True)
            else: rb = Rot.from_euler("ZXY", e[:, [0, 2, 1]], degrees=True)   # yaw, roll, pitch 순
            s.rot = Rot.from_matrix(M.R_ENU_NED @ rb.as_matrix()); s.slerp = Slerp(s.t, s.rot)
    return N2(d)

def thickness(nv, a):
    sel = np.nonzero((rel >= a) & (rel < a + 20 / 60))[0][::2]
    P = np.concatenate([M.to_map(nv, np.load(fs[i]), ts[i], T0, 0.0, rmax=25.0)[0] for i in sel])
    # 노면 후보: 궤적 높이 - (0.4 ~ 1.4) m 사이 (INS 지상고 0.86)
    pos, _ = nv.pose(ts[sel])
    from scipy.spatial import cKDTree
    dtr, j = cKDTree(pos[:, :2]).query(P[:, :2])
    g = (dtr < 6) & (pos[j, 2] - P[:, 2] > 0.4) & (pos[j, 2] - P[:, 2] < 1.4)
    G = P[g]
    key = np.floor(G[:, :2] / 1.0).astype(np.int64); key = key[:, 0] * 100003 + key[:, 1]
    u, inv = np.unique(key, return_inverse=True)
    th = []
    for k in range(len(u)):
        z = G[inv == k, 2]
        if len(z) >= 30: th.append(np.percentile(z, 90) - np.percentile(z, 10))
    return np.median(th) * 100 if th else np.nan

for name, (sp, sr, order) in {"현재(ZYX)": (1, 1, "ZYX"), "pitch 반전": (-1, 1, "ZYX"), "roll 반전": (1, -1, "ZYX"),
                              "둘 다 반전": (-1, -1, "ZYX"), "ZXY 순서": (1, 1, "ZXY")}.items():
    nv = make_nav(sp, sr, order)
    print(f"{name:12s} 노면 두께 [cm]:", [round(thickness(nv, w[2]), 1) for w in wins], flush=True)
