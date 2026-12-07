"""문제 3 리포트 그림·수치: logs/drive/frames.csv (+ npz) → report/fig/p3_*.svg, logs/p3_summary.txt

    python report/make_figs_p3.py [logs/drive]

프레임 오류 e = 1 − mean(F1_center, F1_divider) (GT = CARLA 지도). "어려운 프레임" = e 상위 10%.
라벨 없이 계산 가능한 채굴 신호:
  conf      1 − 평균 map 점수
  temporal  직전 프레임 예측을 ego-motion 보정한 뒤 현재 예측과의 chamfer [m]
  hindsight 이후 3 s 동안 실제 주행한 ego 경로 ↔ 예측 차선 중심선 거리 [m] (오프라인 로그에서만 가능)
  combo     세 신호의 백분위 평균 + 시간 NMS(같은 세그먼트 ±1 s 안에서 하나만)
비교: random, 메타데이터 층화(날씨×교차로 균등).
"""
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import calib  # noqa: E402

LOGS = (sys.argv[1] if len(sys.argv) > 1 else "logs/drive,logs/drive2").split(",")
FACT = sys.argv[2] if len(sys.argv) > 2 else "logs/drive2"     # 위치×날씨 요인 설계 로그 (--fixed_loc)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fig")
os.makedirs(OUT, exist_ok=True)

S1, S2, S3, S4, S5 = "#2a78d6", "#eb6834", "#1baf7a", "#8a5cd1", "#c9a227"
INK, INK2, GRID, SURF, MUTE = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff", "#9b9a96"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "figure.facecolor": SURF, "axes.facecolor": SURF, "svg.fonttype": "none",
})

d = pd.concat([pd.read_csv(os.path.join(x, "frames.csv")).assign(log=x) for x in LOGS
               if os.path.exists(os.path.join(x, "frames.csv"))], ignore_index=True)
d["seg"] = d.log + ":" + d.seg
d["f1"] = d[["f1_center", "f1_div"]].mean(axis=1, skipna=True)
d["err"] = 1 - d.f1
d = d[d.f1.notna()].reset_index(drop=True)


def tmat(x, y, z, yaw):
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    return np.array([[c, -s, 0, x], [s, c, 0, y], [0, 0, 1, z], [0, 0, 0, 1.0]])


# ---------------- hindsight 신호: 미래 ego 경로 ↔ 예측 Center
from scipy.spatial import cKDTree  # noqa: E402
hs = np.full(len(d), np.nan)
for seg, g in d.groupby("seg"):
    g = g.sort_values("t")
    P = g[["ex", "ey", "ez"]].to_numpy()
    for k, (idx, r) in enumerate(g.iterrows()):
        fut = P[k + 1:k + 31]
        if len(fut) < 10:
            continue
        L = calib.carla_to_lidar(tmat(r.ex, r.ey, r.ez, r.eyaw), fut)[:, :2]
        L = L[(L[:, 1] > 3) & (L[:, 1] < 28) & (np.abs(L[:, 0]) < 15)]
        if len(L) < 5:
            continue                                            # 정지/저속: 신호 없음
        z = np.load(os.path.join(r.log, "npz", r.uid + ".npz"))
        Pc = z["Pc"]
        hs[idx] = 3.0 if len(Pc) == 0 else float(np.minimum(cKDTree(Pc).query(L)[0], 3.0).mean())
d["hindsight"] = hs
d["conf"] = 1 - d.score_mean
d["temporal"] = d.temporal_incons

thr = d.err.quantile(0.9)
d["hard"] = d.err >= thr
# 어려운 "사건": 세그먼트 안에서 hard 프레임의 연속 구간(간격 ≤ 5 프레임)
ev = np.full(len(d), -1)
eid = 0
for seg, g in d.sort_values(["seg", "t"]).groupby("seg"):
    last = -99
    for idx, r in g.iterrows():
        if r.hard:
            if r.t - last > 5:
                eid += 1
            ev[idx] = eid
            last = r.t
d["event"] = ev
n_events = eid

lines = []
P = lines.append
P(f"frames {len(d)}, segments {d.seg.nunique()}, hard thr err>={thr:.3f} (F1<={1 - thr:.3f}), hard frames {d.hard.sum()}, events {n_events}")
P(f"overall F1 mean {d.f1.mean():.3f}; center {d.f1_center.mean():.3f} div {d.f1_div.mean():.3f}")
for c in ["weather", "town", "junction"]:
    P(f"-- by {c}: " + "  ".join(f"{k}: F1 {g.f1.mean():.3f} hard {g.hard.mean() * 100:.0f}% n={len(g)}"
                                 for k, g in d.groupby(c)))
# 오류 집중도: 오류 합의 몇 %가 상위 10% 프레임에 있나
es = np.sort(d.err.values)[::-1]
P(f"error share in worst 10% frames: {es[:len(es) // 10].sum() / es.sum() * 100:.1f}%  worst 20%: {es[:len(es) // 5].sum() / es.sum() * 100:.1f}%")
from scipy.stats import spearmanr  # noqa: E402
for s in ["conf", "temporal", "hindsight", "score_border", "n_vec_change", "n_veh_25m", "curv_deg"]:
    m = d[s].notna()
    rho = spearmanr(d.loc[m, s], d.loc[m, "err"]).correlation
    P(f"spearman({s}, err) = {rho:+.3f}  (n={m.sum()})")
# 인접 프레임 상관 (중복성)
ac = []
for seg, g in d.sort_values(["seg", "t"]).groupby("seg"):
    e = g.err.values
    if len(e) > 5:
        ac.append(np.corrcoef(e[:-1], e[1:])[0, 1])
P(f"lag-1 autocorr of frame error within segment: median {np.nanmedian(ac):.2f}")

# ---------------- 채굴 전략 비교
rng = np.random.default_rng(0)
pct = lambda s: d[s].rank(pct=True).fillna(0.5)  # noqa: E731
d["combo_score"] = (pct("conf") + pct("temporal") + pct("hindsight")) / 3


def select(score, k, nms=0):
    order = np.argsort(-score.values, kind="stable")
    if not nms:
        return order[:k]
    picked, block = [], {}
    for i in order:
        s, t = d.seg.iat[i], d.t.iat[i]
        if any(abs(t - u) <= nms for u in block.get(s, [])):
            continue
        picked.append(i)
        block.setdefault(s, []).append(t)
        if len(picked) == k:
            break
    if len(picked) < k:                                        # 남은 예산은 점수순으로 채움
        rest = [i for i in order if i not in set(picked)]
        picked += rest[:k - len(picked)]
    return np.array(picked)


def strat(k, seed):
    r = np.random.default_rng(seed)
    cells = list(d.groupby(["weather", "junction"]).groups.values())
    per = max(1, k // len(cells))
    sel = np.concatenate([r.choice(np.asarray(c), min(per, len(c)), replace=False) for c in cells])
    if len(sel) < k:
        rest = np.setdiff1d(np.arange(len(d)), sel)
        sel = np.r_[sel, r.choice(rest, k - len(sel), replace=False)]
    return sel[:k]


budgets = np.array([0.02, 0.05, 0.1, 0.15, 0.2, 0.3])
strategies = {
    "random": lambda k: np.mean([[d.hard.values[rng.choice(len(d), k, replace=False)].mean(),
                                  len(set(d.event.values[rng.choice(len(d), k, replace=False)]) - {-1})]
                                 for _ in range(50)], axis=0),
    "metadata strat.": lambda k: np.mean([[d.hard.values[strat(k, s)].mean(), len(set(d.event.values[strat(k, s)]) - {-1})]
                                          for s in range(50)], axis=0),
}
for name, col, nms in (("low confidence", "conf", 0), ("temporal incons.", "temporal", 0),
                       ("hindsight path", "hindsight", 0), ("combo + time-NMS", "combo_score", 10)):
    strategies[name] = (lambda col, nms: lambda k: (lambda sel: [d.hard.values[sel].mean(),
                                                                 len(set(d.event.values[sel]) - {-1})])(
        select(d[col].fillna(d[col].median()), k, nms)))(col, nms)

res = {}
for name, f in strategies.items():
    res[name] = np.array([f(max(1, int(b * len(d)))) for b in budgets])
    P(f"{name:18s} " + "  ".join(f"B{int(b * 100)}%: prec {r[0]:.2f} ev {r[1] / n_events * 100:4.0f}%"
                                 for b, r in zip(budgets, res[name])))

with open("logs/p3_summary.txt", "w") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))

# ---------------- Fig 1: 위치×날씨 요인 분석 + 오류 집중도
F = d[d.log == FACT].copy()
F["loc"] = F.town.str.replace("Town", "T") + "-" + F.seg.str.rsplit("_", n=1).str[-1]
W = [w for w in ["clear_noon", "wet_cloudy", "hard_rain", "sunset", "night", "fog"] if w in set(F.weather)]
M = F.groupby(["loc", "weather"]).f1.mean().unstack()[W]
gm = F.err.mean()
ss_tot = ((F.err - gm) ** 2).sum()
ml = F.groupby("loc").err.transform("mean")
mw = F.groupby("weather").err.transform("mean")
mc = F.groupby(["loc", "weather"]).err.transform("mean")
ss_l = ((ml - gm) ** 2).sum()
ss_w = ((mw - gm) ** 2).sum()
ss_c = ((mc - gm) ** 2).sum()
lines.append(f"FACTORIAL ({FACT}, n={len(F)}): variance share location {ss_l / ss_tot * 100:.0f}%, weather {ss_w / ss_tot * 100:.0f}%, "
             f"interaction {(ss_c - ss_l - ss_w) / ss_tot * 100:.0f}%, within-cell (time) {(ss_tot - ss_c) / ss_tot * 100:.0f}%")
lines.append("F1 by loc x weather:\n" + M.round(2).to_string())
lines.append("F1 by weather (factorial): " + "  ".join(f"{w}: {F[F.weather == w].f1.mean():.3f}" for w in W))
with open("logs/p3_summary.txt", "w") as fh:
    fh.write("\n".join(lines) + "\n")
print("\n".join(lines[-3:]))

fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.1, 2.5), gridspec_kw=dict(width_ratios=[1.35, 1]))
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
cmap = LinearSegmentedColormap.from_list("seq", ["#0b3d7a", "#2a78d6", "#a9cdf2", "#f4f8fd"])
im = a1.imshow(M.to_numpy(), cmap=cmap, vmin=0.5, vmax=1.0, aspect="auto")
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        val = M.iat[i, j]
        a1.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7, color="#ffffff" if val < 0.75 else INK)
a1.set_xticks(range(len(W)), [w.replace("_", " ") for w in W], rotation=25, ha="right")
a1.set_yticks(range(M.shape[0]), M.index)
a1.grid(False)
a1.set_title("(a) lane-map F1: location × weather", fontsize=8.5, color=INK, loc="left")
cb_ = fig.colorbar(im, ax=a1, fraction=0.04, pad=0.02)
cb_.ax.tick_params(labelsize=7)
cb_.outline.set_visible(False)

es = np.sort(d.err.values)[::-1]
cum = np.cumsum(es) / es.sum()
fx = np.arange(1, len(es) + 1) / len(es)
a2.plot(fx * 100, cum * 100, color=S1, lw=2)
a2.plot([0, 100], [0, 100], color=MUTE, lw=1, ls="--")
k10 = len(es) // 10
a2.plot([10], [cum[k10 - 1] * 100], "o", color=S2, ms=5)
a2.annotate(f"worst 10% frames\n= {cum[k10 - 1] * 100:.0f}% of total error", (10, cum[k10 - 1] * 100),
            xytext=(28, 30), fontsize=7.5, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
a2.set_xlabel("frames, sorted by error [%]")
a2.set_ylabel("cumulative error [%]")
a2.set_title("(b) error concentration", fontsize=8.5, color=INK, loc="left")
fig.tight_layout(w_pad=2.0)
fig.savefig(os.path.join(OUT, "p3_fig1_slices.svg"))

# ---------------- Fig 2: 채굴 전략 비교
fig, (b1, b2) = plt.subplots(1, 2, figsize=(7.1, 2.45))
cols = {"random": MUTE, "metadata strat.": S5, "low confidence": S4, "temporal incons.": S3,
        "hindsight path": S1, "combo + time-NMS": S2}
for name, r in res.items():
    ls = "--" if name in ("random", "metadata strat.") else "-"
    b1.plot(budgets * 100, r[:, 0] * 100, ls, marker="o", ms=3.5, lw=1.8, color=cols[name], label=name)
    b2.plot(budgets * 100, r[:, 1] / n_events * 100, ls, marker="o", ms=3.5, lw=1.8, color=cols[name])
b1.set_xlabel("labeling budget [% of pool]")
b1.set_ylabel("hard frames in selection [%]")
b1.set_title("(a) precision of mined set", fontsize=8.5, color=INK, loc="left")
b2.set_xlabel("labeling budget [% of pool]")
b2.set_ylabel("hard events covered [%]")
b2.set_title(f"(b) coverage of distinct hard events (n={n_events})", fontsize=8.5, color=INK, loc="left")
b1.legend(frameon=False, fontsize=7, loc="upper right", ncol=1)
fig.tight_layout(w_pad=2.0)
fig.savefig(os.path.join(OUT, "p3_fig2_mining.svg"))
d.to_csv("logs/p3_frames_scored.csv", index=False)
print("saved figs")
