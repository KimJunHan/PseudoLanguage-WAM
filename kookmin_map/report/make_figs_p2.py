"""문제 2 리포트 그림: logs/p2_probe.csv → report/fig/p2_*.svg

    python report/make_figs_p2.py [logs/p2_probe.csv]
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

CSV = sys.argv[1] if len(sys.argv) > 1 else "logs/p2_probe.csv"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fig")
os.makedirs(OUT, exist_ok=True)

S1, S2, S3 = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "figure.facecolor": SURF, "axes.facecolor": SURF, "svg.fonttype": "none",
})

d = pd.read_csv(CSV)
order = list(dict.fromkeys(d.obj))
short = {"car (seen)": "car*", "hay bale": "hay bale", "dumpster": "dumpster", "dog house": "dog house",
         "vending machine": "vending", "kiosk": "kiosk", "food cart": "food cart", "bus stop": "bus stop"}
labels = [short[o] for o in order]
x = np.arange(len(order))

# ---------------- Fig 1: 카메라 단독 모델의 한계 + 거리 단서 비교
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.1, 2.45), gridspec_kw=dict(width_ratios=[1, 1.25]))
y0 = d[d.yaw_off == 0]
rec3 = [(y0[y0.obj == o].hip_score >= 0.3).mean() for o in order]
rec1 = [(y0[y0.obj == o].hip_score >= 0.1).mean() for o in order]
w = 0.38
a1.bar(x - w / 2, rec3, w, color=S1, label="score ≥ 0.3", edgecolor=SURF, linewidth=1)
a1.bar(x + w / 2, rec1, w, color=S1, alpha=0.4, label="score ≥ 0.1", edgecolor=SURF, linewidth=1)
a1.set_xticks(x, labels, rotation=40, ha="right")
a1.set_ylim(0, 1.05)
a1.set_ylabel("HiP-AD recall (yaw 0°)")
a1.set_title("(a) camera-only model: unseen classes", fontsize=8.5, color=INK, loc="left")
a1.legend(frameon=False, fontsize=7.5, loc="upper right")
a1.text(0, rec3[0] + 0.03, f"{rec3[0]:.2f}", ha="center", va="bottom", fontsize=7.5, color=INK)

geo = [((g.geo_front - g.gt_front).abs() / g.gt_front).median() * 100 for _, g in d.groupby("obj", sort=False)]
pri = [((g.prior_front - g.gt_front).abs() / g.gt_front).median() * 100 for _, g in d.groupby("obj", sort=False)]
a2.bar(x - w / 2, pri, w, color=S2, label="size prior (H = 1.5 m car)", edgecolor=SURF, linewidth=1)
a2.bar(x + w / 2, geo, w, color=S3, label="ground contact (class-agnostic)", edgecolor=SURF, linewidth=1)
a2.set_xticks(x, labels, rotation=40, ha="right")
a2.set_ylabel("median |ΔZ| / Z  [%]")
a2.set_title("(b) mono distance cue error (oracle 2D mask)", fontsize=8.5, color=INK, loc="left")
a2.legend(frameon=False, fontsize=7.5, loc="upper left")
fig.tight_layout(w_pad=2.0)
fig.savefig(os.path.join(OUT, "p2_fig1_camera.svg"))

# ---------------- Fig 2: 단일 sweep LiDAR 자동 라벨 품질 vs 거리 (객체 점 = semantic LiDAR object idx, 분할 오류 제외)
fig, (b1, b2) = plt.subplots(1, 2, figsize=(7.1, 2.2))
L = d[d.lido_n >= 3].copy()
big, small = np.maximum(L.gt_l, L.gt_w), np.minimum(L.gt_l, L.gt_w)
L["size_err"] = ((L.lido_l / big - 1).abs() + (L.lido_w / small - 1).abs() + (L.lido_h / L.gt_h - 1).abs()) / 3 * 100
L["yaw_ok"] = (L.lido_yaw_err < 15) * 100
L["unseen"] = L.role != "reference"
for (lab, sub), col in zip((("unseen objects (7)", L[L.unseen]), ("car (seen)", L[~L.unseen])), (S1, S2)):
    g = sub.groupby("dist")
    b1.plot(g.lido_n.median().index, g.lido_n.median().values, "-o", color=col, lw=2, ms=4, label=lab)
    b2.plot(g.size_err.median().index, g.size_err.median().values, "-o", color=col, lw=2, ms=4, label=lab)
b1.set_yscale("log")
b1.set_xlabel("distance [m]")
b1.set_ylabel("points on object")
b1.set_title("(a) LiDAR points per object, 1 sweep", fontsize=8.5, color=INK, loc="left")
b2.set_xlabel("distance [m]")
b2.set_ylabel("box size error [%]")
b2.set_title("(b) single-sweep box fit size error", fontsize=8.5, color=INK, loc="left")
for ax in (b1, b2):
    ax.legend(frameon=False, fontsize=7.5)
fig.tight_layout(w_pad=2.0)
fig.savefig(os.path.join(OUT, "p2_fig2_lidar.svg"))
print("saved", os.listdir(OUT))
