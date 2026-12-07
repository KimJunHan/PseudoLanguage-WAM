"""문제 1 리포트 그림: results.csv → report/fig/*.svg

    python report/make_figs.py [results.csv]

상대 비율 = (Ẑ/Z)_preset / (Ẑ/Z)_base  (같은 frame = 같은 GT 거리).
시뮬레이터 자체 오프셋(base 0.94)을 제거해 '기준 차량에서는 오프셋 없음' 가정과 맞춘다.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

CSV = sys.argv[1] if len(sys.argv) > 1 else "results.csv"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fig")
os.makedirs(OUT, exist_ok=True)

# dataviz reference palette (light): slot 1-3 + 텍스트/그리드 토큰
S1, S2, S3 = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "figure.facecolor": SURF, "axes.facecolor": SURF, "svg.fonttype": "none",
})

d = pd.read_csv(CSV).dropna(subset=["det_depth"])
base = d[(d.config == "base") & (d.cond == "A")].set_index("frame")


def rel(cfg, cond):
    g = d[(d.config == cfg) & (d.cond == cond)].set_index("frame")
    r = (g.ratio / base.ratio).dropna()
    return g.loc[r.index, "gt_depth"].values, r.values


def binned(z, r, edges=np.arange(8, 62, 4)):
    c, m = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        k = (z >= lo) & (z < hi)
        if k.sum() >= 3:
            c.append(z[k].mean()); m.append(r[k].mean())
    return np.array(c), np.array(m)


def panel(ax, series, title):
    ax.axhline(1.0, color=INK2, lw=0.8, ls=(0, (4, 3)))
    ax.axhspan(0.95 - 0.004, 0.95 + 0.004, color="#f3d9cc", lw=0)          # 문제의 −5% 띠
    for (cfg, lab, col, dy) in series:
        z, r = rel(cfg, "A")
        ax.scatter(z, r, s=5, color=col, alpha=0.18, lw=0)
        cz, cm = binned(z, r)
        ax.plot(cz, cm, color=col, lw=2, solid_capstyle="round")
        ax.annotate(lab, (cz[-1], cm[-1]), xytext=(5, dy), textcoords="offset points",
                    va="center", color=INK, fontsize=8)
    ax.set_title(title, loc="left", fontsize=9, color=INK, pad=6)
    ax.set_xlabel("GT longitudinal distance Z [m]")
    ax.set_xlim(6, 68); ax.set_ylim(0.92, 1.08)


fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True)
panel(axs[0], [("f105", "focal +5%", S1, 0), ("f095", "focal −5%", S2, 0)], "(a) Intrinsic (focal) change")
panel(axs[1], [("h+0.30", "height +0.30 m", S1, 2), ("p+1", "pitch +1°", S2, 4), ("p-1", "pitch −1°", S3, -9)],
      "(b) Extrinsic (height / pitch) change")
axs[0].set_ylabel("relative Ẑ/Z  (vs. reference vehicle)")
axs[0].text(30, 0.938, "observed problem: −5%", color="#a8461f", fontsize=7.5, ha="center", va="center")
fig.tight_layout(w_pad=2.5)
fig.savefig(os.path.join(OUT, "fig1_signature.svg"))

# Fig 2: 조건 A(기본 calib) vs B(재계산 calib) — 프리셋별 평균 상대 비율
cfgs = ["f105", "f095", "h+0.08", "h+0.30", "p+1", "p-1"]
labs = ["focal\n+5%", "focal\n−5%", "height\n+0.08", "height\n+0.30", "pitch\n+1°", "pitch\n−1°"]
mA = [rel(c, "A")[1].mean() - 1 for c in cfgs]
mB = [rel(c, "B")[1].mean() - 1 for c in cfgs]
x = np.arange(len(cfgs)); w = 0.36
fig, ax = plt.subplots(figsize=(7.2, 2.3))
ax.axhline(0, color=INK2, lw=0.8)
for xs, v, col, lab in [(x - w / 2 - 0.01, mA, S2, "A: default calib (as deployed)"),
                        (x + w / 2 + 0.01, mB, S1, "B: re-computed calib")]:
    ax.bar(xs, np.array(v) * 100, w, color=col, label=lab)
for xi, v in zip(x, mA):
    if abs(v) > 0.02:
        ax.annotate(f"{v * 100:+.1f}%", (xi - w / 2, v * 100), xytext=(0, 3 if v > 0 else -10),
                    textcoords="offset points", ha="center", fontsize=7.5, color=INK)
ax.set_xticks(x); ax.set_xticklabels(labs)
ax.set_ylabel("mean distance error [%]"); ax.set_ylim(-7, 7.5)
ax.legend(frameon=False, fontsize=7.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig2_calib_ab.svg"))
print("saved", os.listdir(OUT))
