"""WAM 폐루프 제어기 교체 그림 → sonata/hdmap/paper/figs/fig15_wam_ctrl.png (호스트 python3, make_stats_ctrl.py 다음)
  (a) 경로별 DS: B2D PID / cascade / cascade+잔차   (b) HardBreak 경로 24330: cascade 제동 vs 같은 계획의 그림자 B2D PID 제동"""
import glob, json, os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

R = os.path.dirname(os.path.abspath(__file__)); SV = os.path.join(R, ".."); P = os.path.join(SV, "sonata/hdmap/paper")
for f in glob.glob(f"{P}/fonts/*.ttf"): font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": ["NanumGothic"], "font.size": 9, "axes.linewidth": 0.6, "axes.unicode_minus": False})
st = json.load(open(f"{P}/stats_ctrl.json"))["wam"]
C = [("b2d_pid_ctrl6", "B2D PID", "#2E5C9A"), ("cascade_ctrl6", "계층 제어(cascade)", "#E08A1E"), ("cascade_res_ctrl6", "cascade + 잔차 PPO", "#B8433A")]
fig, ax = plt.subplots(1, 2, figsize=(11, 3.3), gridspec_kw=dict(width_ratios=[1.15, 1]))
ids = [r["id"] for r in st["b2d_pid_ctrl6"]["routes"]]
lab = [f"{r['id']}\n{r.get('name', '').replace('SignalizedJunctionRightTurn','SignalJuncRight').replace('PedestrianCrossing','PedCrossing').replace('HardBreakRoute','HardBreak')}" for r in st["b2d_pid_ctrl6"]["routes"]]
x = np.arange(len(ids)); w = 0.26
for i, (n, nm, c) in enumerate(C):
    ds = [r["ds"] for r in st[n]["routes"]]
    ax[0].bar(x + (i - 1) * w, ds, w, color=c, label=f"{nm} (평균 {st[n]['ds']:.1f})")
    for xi, r in zip(x, st[n]["routes"]):
        if r["inf"].get("collisions_vehicle"): ax[0].text(xi + (i - 1) * w, r["ds"] + 1.5, "충", ha="center", fontsize=6.5, color=c)
ax[0].set_xticks(x); ax[0].set_xticklabels(lab, fontsize=7); ax[0].set_ylim(0, 115); ax[0].set_ylabel("Driving Score")
ax[0].legend(fontsize=7.5, loc="upper left", ncol=3, frameon=False); ax[0].set_title("(a) 경로별 DS (충 = 차량 충돌)", fontsize=9.5)
f = sorted(glob.glob(f"{SV}/rl/wam_cl/runs/cascade_ctrl6/save/ctrl_*24330*.npz"))[0]
L = np.load(f)["log"]; t = L[:, 0] * 0.05
a2 = ax[1]; a3 = a2.twinx(); a3.plot(t, L[:, 1] * 3.6, color="#888", lw=1); a3.set_ylabel("속도 (km/h, 회색)", color="#666"); a3.spines[["top"]].set_visible(False)
a2.fill_between(t, 0, L[:, 7], step="post", color="#2E5C9A", alpha=0.35, lw=0, label="그림자 B2D PID 제동")
a2.plot(t, L[:, 4], color="#E08A1E", lw=1.1, label="cascade 제동")
a2.set_xlabel("시간 (s)"); a2.set_ylabel("제동 명령"); a2.set_ylim(0, 1.25); a3.set_ylim(0, None); a2.legend(fontsize=7.5, loc="center right", frameon=False, ncol=1); a2.set_zorder(a3.get_zorder() + 1); a2.patch.set_visible(False)
a2.set_title("(b) HardBreak 24330: 같은 계획에 대한 제동 명령", fontsize=9.5)
for a in ax: a.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); out = f"{P}/figs/fig15_wam_ctrl.png"; fig.savefig(out, dpi=200); print("saved", out)
