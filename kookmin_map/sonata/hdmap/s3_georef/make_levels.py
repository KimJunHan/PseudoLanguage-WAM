"""지상/지하 구간 판정: GLIM 궤적 시각 중 RTK fixed 기준 궤적이 3 s 이상 없는 구간(+2 s 여유, 10 s 이상)을 지하주차장으로 본다.
  python make_levels.py traj_5186.tum ref_rtk_fixed.tum levels.json"""
import sys, json, numpy as np
T = np.loadtxt(sys.argv[1]); t = T[:, 0]; tf = np.loadtxt(sys.argv[2])[:, 0]
j = np.clip(np.searchsorted(tf, t), 1, len(tf) - 1); gap = np.minimum(np.abs(tf[j] - t), np.abs(tf[j - 1] - t)); under = gap > 3.0
iv = []; s = None
for k in range(len(t)):
    if under[k] and s is None: s = t[k]
    if (not under[k] or k == len(t) - 1) and s is not None: iv.append([float(s - 2), float(t[k] + 2)]); s = None
iv = [v for v in iv if v[1] - v[0] > 10]
json.dump(dict(underground=iv, note="RTK fixed 공백 >3 s (+2 s 여유) 로 판정한 지하주차장 구간, unix 초", t_start=float(t[0])), open(sys.argv[3], "w"), indent=1)
print("underground (s from start):", [(round(a - t[0]), round(b - t[0])) for a, b in iv], " surface frac %.2f" % (1 - under.mean()))
