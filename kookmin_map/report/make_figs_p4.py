"""문제 4 리포트 그림·수치: logs/drive/objects.csv → report/fig/p4_*.svg, logs/p4_summary.txt

    python report/make_figs_p4.py [logs/drive]

(1) 클래스·거리별 LiDAR 점 수 → "3D 상자를 근거 있게 그릴 수 있는가"의 측정 가능한 기준
(2) 라벨러 판단 잡음 시뮬레이션: 가시율 v 를 라벨러가 v̂ = v + N(0, σ) 로 본다고 할 때
    정책 A (이진: v̂ ≥ 0.5 → GT, 아니면 미라벨=Background)
    정책 B (3분류: v̂ ≥ 0.5 GT, 0 < v̂ < 0.5 Ignore, 안 보이면 Background)
    정책 C (B + 가시율·점 수를 도구가 계산, 라벨러는 확인만 → σ_tool)
    두 라벨러가 같은 객체를 GT vs Background 로 갈라 놓는 "유해 불일치" 비율
(3) 같은 크기 잡음에서 클래스별 라벨러 간 BEV IoU → 클래스별 QA 허용치
(4) 시뮬레이터 GT 상자 밖 LiDAR 점 비율 → 상자 규약(사지·트레일러) 명시 필요성
"""
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

LOG = sys.argv[1] if len(sys.argv) > 1 else "logs/drive"
TAG = os.environ.get("P4_TAG", "")   # 캠퍼스 판(p4_kookmin.py) 결과를 원본 그림·요약과 따로 저장
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fig")
S1, S2, S3, S4, S5, S6 = "#2a78d6", "#eb6834", "#1baf7a", "#8a5cd1", "#c9a227", "#d6407a"
INK, INK2, GRID, SURF, MUTE = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff", "#9b9a96"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "figure.facecolor": SURF, "axes.facecolor": SURF, "svg.fonttype": "none",
})

o = pd.concat([pd.read_csv(os.path.join(x, "objects.csv")) for x in LOG.split(",") if os.path.exists(os.path.join(x, "objects.csv"))],
              ignore_index=True)
o["cls"] = o.cls.str.lower().replace({"van": "car"})
CLS = [c for c in ["pedestrian", "bicycle", "motorcycle", "car", "bus", "truck"] if c in set(o.cls)]
COL = dict(zip(["pedestrian", "bicycle", "motorcycle", "car", "bus", "truck"], [S1, S2, S3, S4, S5, S6]))
lines = []
P = lines.append
P(f"objects {len(o)}: " + ", ".join(f"{c} {int((o.cls == c).sum())}" for c in CLS))

# ---------------- (1) LiDAR 점 수 vs 거리
bins = np.arange(0, 65, 5)
o["db"] = pd.cut(o.dist, bins)
med = o.groupby(["cls", "db"]).lidar_pts.median().unstack()
few = o.assign(f=o.lidar_pts < 10).groupby(["cls", "db"]).f.mean().unstack()
P("median lidar pts by 5 m bin:\n" + med.round(0).to_string())
P("frac(<10 pts):\n" + few.round(2).to_string())
for c in CLS:
    g = o[o.cls == c]
    r = g.groupby("db").lidar_pts.median()
    ok = [b.right for b, v in r.items() if v >= 10]
    P(f"{c}: median pts >= 10 up to {max(ok) if ok else 0} m")

# ---------------- (2) 가시율과 라벨러 잡음
f = o[(o.in_front == 1) & (o.box2d_in_img > 0.5) & (o.box2d_area > 0)].copy()
f["raw"] = f.vis_px / (f.box2d_area * f.box2d_in_img)
fill = f[f.dist < 30].groupby("cls").raw.quantile(0.9)              # 가림 없는 객체의 상자 채움률 ≈ 상위 10%
f["v"] = (f.raw / f.cls.map(fill)).clip(0, 1)
P("box fill (p90) by class: " + ", ".join(f"{c} {v:.2f}" for c, v in fill.items()))
P(f"visibility v: n={len(f)}, frac v<0.5 = {(f.v < 0.5).mean():.2f}, frac 0.3<v<0.7 = {((f.v > 0.3) & (f.v < 0.7)).mean():.2f}")
P(f"camera-visible (v>=0.5) but <5 LiDAR pts: {((f.v >= 0.5) & (f.lidar_pts < 5)).mean() * 100:.1f}%  "
  f"LiDAR>=10 pts but camera v<0.1: {((f.lidar_pts >= 10) & (f.v < 0.1)).mean() * 100:.1f}%")
for c, g in f.groupby("cls"):
    P(f"  {c:10s} cam-only {((g.v >= 0.5) & (g.lidar_pts < 5)).mean() * 100:4.1f}%  lidar-only {((g.lidar_pts >= 10) & (g.v < 0.1)).mean() * 100:4.1f}%")
f = f[f.cls != "motorcycle"]          # 오토바이: 라이더/차체 instance 분리로 가시율 정규화가 불안정 → 시뮬레이션에서 제외
P(f"visibility sim on n={len(f)} (motorcycle excluded), frac 0.3<v<0.7 = {((f.v > 0.3) & (f.v < 0.7)).mean():.2f}")
v = f.v.to_numpy()
rng = np.random.default_rng(0)
SIG = np.linspace(0.0, 0.3, 13)
MISS = 0.05             # 이 아래로 보이면 라벨러가 객체를 못 보고 지나친다(미라벨 = Background)


def harmful(v, sig, policy, R=200):
    out = []
    for _ in range(R // 10):
        a = v + rng.normal(0, sig, len(v))
        b = v + rng.normal(0, sig, len(v))
        if policy == "A":
            la, lb = a >= 0.5, b >= 0.5                          # True=GT, False=Background
            out.append((la != lb).mean())
        else:
            ga, gb = a >= 0.5, b >= 0.5
            ba, bb = a < MISS, b < MISS                          # Background(미라벨)
            out.append(((ga & bb) | (gb & ba)).mean())
    return float(np.mean(out))


curves = {"A: binary (GT / Background)": [harmful(v, s, "A") for s in SIG],
          "B: GT / Ignore band / Background": [harmful(v, s, "B") for s in SIG]}
sig_tool = 0.03
for name, c in curves.items():
    P(f"{name}: " + " ".join(f"σ={s:.2f}:{x * 100:.1f}%" for s, x in zip(SIG, c)))
cC = harmful(v, sig_tool, "B")
P(f"C: tool-measured (σ={sig_tool}): {cC * 100:.2f}%")
a, b = v + rng.normal(0, 0.15, len(v)), v + rng.normal(0, 0.15, len(v))
P(f"policy B @σ=0.15: GT<->Ignore flips {((a >= 0.5) != (b >= 0.5)).mean() * 100:.1f}% (학습·평가에서 무시되는 쪽이라 모순 감독은 아님)")
# 이진 정책에서 경계(0.3~0.7) 객체가 불일치에서 차지하는 비중
a, b = v + rng.normal(0, 0.15, len(v)), v + rng.normal(0, 0.15, len(v))
dis = (a >= 0.5) != (b >= 0.5)
P(f"policy A @σ=0.15: disagreement {dis.mean() * 100:.1f}%, of which v in [0.3,0.7]: {((v > 0.3) & (v < 0.7))[dis].mean() * 100:.0f}%")

# ---------------- (3) 라벨러 간 BEV IoU — 같은 잡음, 클래스별
from shapely.geometry import Polygon  # noqa: E402
DIMS = {"pedestrian": (0.7, 0.7), "bicycle": (1.8, 0.6), "motorcycle": (2.1, 0.8), "car": (4.6, 1.9),
        "bus": (12.0, 2.6), "truck": (8.0, 2.5)}
NOISE = dict(c=0.05, s=0.03, yaw=math.radians(2.0))


def poly(x, y, l, w, t):
    c, s = math.cos(t), math.sin(t)
    pts = [(x + c * dx - s * dy, y + s * dx + c * dy) for dx, dy in ((l / 2, w / 2), (l / 2, -w / 2), (-l / 2, -w / 2), (-l / 2, w / 2))]
    return Polygon(pts)


iou = {}
for c, (L, Wd) in DIMS.items():
    vals = []
    for _ in range(2000):
        bx = [poly(rng.normal(0, NOISE["c"]), rng.normal(0, NOISE["c"]), L * (1 + rng.normal(0, NOISE["s"])),
                   Wd * (1 + rng.normal(0, NOISE["s"])), rng.normal(0, NOISE["yaw"])) for _ in range(2)]
        vals.append(bx[0].intersection(bx[1]).area / bx[0].union(bx[1]).area)
    iou[c] = np.array(vals)
    P(f"inter-labeler BEV IoU {c:10s}: median {np.median(iou[c]):.3f}  p5 {np.percentile(iou[c], 5):.3f}")

# ---------------- (4) 시뮬레이터 GT 상자 밖 점
q = o[o.out_frac.notna()]
for c in CLS:
    g = q[q.cls == c]
    if len(g):
        P(f"GT box convention {c:10s}: objects with >5% pts outside box {(g.out_frac > 0.05).mean() * 100:4.0f}%, "
          f"median overshoot {g.out_max_m.clip(lower=0).median():.2f} m (n={len(g)})")
hgv = q[q.type_id.str.contains("european_hgv")]
if len(hgv):
    P(f"european_hgv (tractor-trailer): pts outside {hgv.out_frac.median() * 100:.0f}%, overshoot {hgv.out_max_m.median():.2f} m")

with open(f"logs/p4_summary{TAG}.txt", "w") as fh:
    fh.write("\n".join(lines) + "\n")
print("\n".join(lines))

# ---------------- Fig 1
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.1, 2.45))
ctr = (bins[:-1] + bins[1:]) / 2
for c in CLS:
    m = med.loc[c].reindex(med.columns).to_numpy(dtype=float)
    ok = ~np.isnan(m)
    a1.plot(ctr[ok], np.maximum(m[ok], 0.8), "-o", ms=3, lw=1.8, color=COL[c], label=c)
a1.axhline(10, color=INK2, lw=0.9, ls="--")
a1.text(61, 11.5, "10 pts", fontsize=7, color=INK2, ha="right")
a1.set_yscale("log")
a1.set_xlabel("distance [m]")
a1.set_ylabel("LiDAR points on object (median)")
a1.set_title("(a) evidence for a 3D box, by class", fontsize=8.5, color=INK, loc="left")
a1.set_ylim(0.7, 2e6)
a1.legend(frameon=False, fontsize=7, ncol=3, loc="upper right")
for (name, c), col, ls in zip(curves.items(), (S2, S1), ("-", "-")):
    a2.plot(SIG, np.array(c) * 100, ls, marker="o", ms=3, lw=1.8, color=col, label=name)
a2.plot([sig_tool], [cC * 100], "D", color=S3, ms=6, label="C: B + tool-measured visibility")
a2.set_xlabel("labeler noise in judging visibility, σ")
a2.set_ylabel("GT vs Background flips [%]")
a2.set_title("(b) labeler disagreement by policy", fontsize=8.5, color=INK, loc="left")
a2.legend(frameon=False, fontsize=7, loc="upper left")
fig.tight_layout(w_pad=2.0)
fig.savefig(os.path.join(OUT, f"p4_fig1_policy{TAG}.svg"))

# ---------------- Fig 2: 클래스별 라벨러 간 IoU
fig, b1 = plt.subplots(1, 1, figsize=(3.5, 2.2))
names = list(DIMS)
parts = b1.boxplot([iou[c] for c in names], vert=True, widths=0.55, showfliers=False, patch_artist=True,
                   medianprops=dict(color=INK, lw=1.2))
for pt, c in zip(parts["boxes"], names):
    pt.set_facecolor(COL[c])
    pt.set_alpha(0.75)
    pt.set_edgecolor(SURF)
b1.set_xticks(range(1, len(names) + 1), [n[:5] if n != "motorcycle" else "moto" for n in names])
b1.set_ylabel("BEV IoU between 2 labelers")
b1.set_title("same noise: ±5 cm, ±3 %, ±2°", fontsize=8.5, color=INK, loc="left")
fig.tight_layout()
fig.savefig(os.path.join(OUT, f"p4_fig2_iou{TAG}.svg"))
print("saved figs")
