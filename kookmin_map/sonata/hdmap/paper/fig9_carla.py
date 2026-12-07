"""Fig. 9: 보정 지도로 CARLA+Autoware 주행 (정·역방향).  sv 컨테이너 시스템 python3 (lanelet2):
  python3 sonata/hdmap/paper/fig9_carla.py"""
import csv, json, glob, numpy as np, lanelet2
from lanelet2.projection import UtmProjector
from lanelet2.io import Origin
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager
R = "/workspace/sv"; OUT = f"{R}/sonata/hdmap/paper/figs"
for f in glob.glob(f"{R}/sonata/hdmap/paper/fonts/*.ttf"): font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": ["DejaVu Sans", "NanumGothic"], "font.size": 8, "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
                     "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.titlesize": 8.5})
mp, _ = lanelet2.io.loadRobust("/root/autoware_data/maps/Kookmin_carla/lanelet2_map.osm", UtmProjector(Origin(37.611848630, 126.995243132)))
runs = [("logs/drive13.csv", "(a) r5_fwd → r7a_bwd (forward)"), ("logs/drive14.csv", "(b) r7a_fwd → r5_bwd (reverse)")]
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw=dict(wspace=0.05)); S = {}
for ax, (f, ttl) in zip(axs, runs):
    for ll in mp.laneletLayer:
        for b in (ll.leftBound, ll.rightBound):
            P = np.array([[p.x, p.y] for p in b]); ax.plot(P[:, 0], P[:, 1], color="#adb5bd", lw=0.4)
    rows = list(csv.DictReader(open(f"{R}/{f}"))); A = np.array([[float(r[k]) for k in ("t", "x", "y", "speed", "lane_dev", "traj_dev")] for r in rows])
    sc = ax.scatter(A[:, 1], A[:, 2], c=A[:, 3], s=1.2, cmap="viridis", vmin=0, vmax=3.3, rasterized=True)
    ax.plot(A[0, 1], A[0, 2], "o", color="#2b8a3e", ms=5); ax.plot(A[-1, 1], A[-1, 2], "*", color="#e03131", ms=8)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(ttl, loc="left")
    mv = A[:, 3] > 0.3; ld = np.abs(A[:, 4]); td = np.abs(A[:, 5]); td = td[np.isfinite(td)]
    S[f] = dict(wall_time_s=float(A[-1, 0]), lane_dev_mean=float(ld[mv].mean()), lane_dev_p95=float(np.percentile(ld[mv], 95)), lane_dev_max=float(ld.max()),
                traj_dev_p95=float(np.percentile(td, 95)), traj_dev_max=float(td.max()), speed_mean=float(A[mv, 3].mean()), length_m=float(np.sum(np.linalg.norm(np.diff(A[:, 1:3], axis=0), axis=1))))
    ax.text(0.02, 0.03, f"{S[f]['length_m']:.0f} m, mean {S[f]['speed_mean']:.1f} m/s, arrived", transform=ax.transAxes, fontsize=6.5)
ax.plot([180, 230], [-215, -215], color="k", lw=2); ax.text(205, -208, "50 m", ha="center", fontsize=6.5)
cb = fig.colorbar(sc, ax=axs, fraction=0.02, pad=0.01); cb.set_label("speed [m/s]", fontsize=7); cb.ax.tick_params(labelsize=6)
fig.savefig(f"{OUT}/fig9_carla_drive.pdf"); fig.savefig(f"{OUT}/fig9_carla_drive.png", dpi=300)
json.dump(S, open(f"{R}/sonata/hdmap/paper/stats_carla.json", "w"), indent=1); print(json.dumps(S, indent=1))
