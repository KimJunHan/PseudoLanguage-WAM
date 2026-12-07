"""GLIM 전역 최적화가 같은 모양의 1·2층을 같은 높이로 합친 것을 고친다 (xy·자세는 GLIM 그대로).
경사로 구간에서만 INS 수직속도 적분(∫-vd, 바퀴속도×pitch 와 일치 확인)으로 높이 변화를 넣고, 층 위에서는 오프셋을 유지.
  python fix_floor_z.py DUMP_IN DUMP_OUT nav.npz RAMP0_T0 RAMP0_T1 [RAMP1_T0 RAMP1_T1 ...]   (bag 시작 기준 초)
끝(지상)에서 남는 높이 차는 마지막 층 구간에 선형으로 나눠 없앰."""
import sys, os, shutil, numpy as np
din, dout, navf = sys.argv[1:4]; R = [(float(a), float(b)) for a, b in zip(sys.argv[4::2], sys.argv[5::2])]
n = np.load(navf); cols = list(n["cols"]); N = n["nav"]; tn = N[:, 0]; vd = N[:, cols.index("vd")]
zI = -np.r_[0, np.cumsum(vd[1:] * np.diff(tn))]
os.makedirs(dout, exist_ok=True)
for f in os.listdir(din):
    if not os.path.isdir(os.path.join(din, f)) and not f.startswith("traj"): shutil.copy(os.path.join(din, f), dout)
T0 = np.loadtxt(os.path.join(din, "traj_lidar.txt"))[0, 0]
def fix(name):
    T = np.loadtxt(os.path.join(din, name)); t = T[:, 0]; zg = T[:, 3]; zi = np.interp(t, tn, zI); rel = t - T0
    D = np.zeros(len(t)); cur = 0.0; last_end = 0.0
    for a, b in R:
        m = (rel >= a) & (rel <= b); ka, kb = np.searchsorted(rel, a), min(np.searchsorted(rel, b), len(t) - 1)
        D[(rel > last_end) & (rel < a)] = cur
        D[m] = cur + (zi[m] - zi[ka]) - (zg[m] - zg[ka])
        cur = cur + (zi[kb] - zi[ka]) - (zg[kb] - zg[ka]); last_end = b
    D[rel > last_end] = cur
    print(name, "구간별 보정:", [round(float(np.median(D[(rel > x) & (rel < y)])), 2) for x, y in zip([0] + [b for _, b in R], [a for a, _ in R] + [rel[-1]])], "끝 잔차", round(cur, 2))
    T[:, 3] = zg + D; np.savetxt(os.path.join(dout, name), T, fmt="%.9f")
    return T
for nm in ("traj_lidar.txt", "traj_imu.txt"): T = fix(nm)
rel = T[:, 0] - T0
print("높이:", " ".join(f"{a}:{T[np.searchsorted(rel, a), 3]:.1f}" for a in range(0, 860, 40)))
