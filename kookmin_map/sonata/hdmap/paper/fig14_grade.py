"""Fig 14: 캠퍼스·지하주차장 경사 (Kookmin_carla_3d lanelet 중심선, 10 m 창). stats_grade.json 은 _grade_stats.py.
  (sv 컨테이너) python3 sonata/hdmap/paper/fig14_grade.py"""
import re, json, numpy as np, lanelet2
from lanelet2.projection import UtmProjector
from lanelet2.io import Origin
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
D = "/workspace/sv/sonata/hdmap/paper"; F = D + "/figs"
font_manager.fontManager.addfont(f"{D}/fonts/NanumGothic.ttf")
plt.rcParams.update({"font.family": "NanumGothic", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.unicode_minus": False})
m = lanelet2.io.load("/root/autoware_data/maps/Kookmin_carla_3d/lanelet2_map.osm", UtmProjector(Origin(37.611848630, 126.995243132)))
pts = []
for l in m.laneletLayer:
    n = l.attributes["name"] if "name" in l.attributes else ""
    P = np.array([[p.x, p.y, p.z] for p in l.centerline]); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1))]
    if s[-1] < 3: continue
    u = np.arange(0, s[-1] + 1e-6, 1.0); X = np.array([np.interp(u, s, P[:, k]) for k in range(3)]).T; w = min(10, len(u) - 1)
    g = np.abs(X[w:, 2] - X[:-w, 2]) / w * 100; g = np.r_[g, np.full(len(X) - len(g), g[-1])]
    mm = re.match(r"^(B\d)_", n); cat = "campus" if not mm else mm.group(1) + ("_ramp" if re.search(r"entry|exit", n) else "_floor")
    for x, y, z, gg in zip(X[:, 0], X[:, 1], X[:, 2], g): pts.append((x, y, z, gg, cat))
xs = np.array([p[0] for p in pts]); ys = np.array([p[1] for p in pts]); zs = np.array([p[2] for p in pts]); gs = np.array([p[3] for p in pts]); cs = np.array([p[4] for p in pts])
S = json.load(open(D + "/stats_grade.json"))
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.6), gridspec_kw=dict(width_ratios=[1.25, 1.25, 1]))
cm = (cs == "campus")
sc = ax[0].scatter(xs[cm], ys[cm], c=np.clip(gs[cm], 0, 12), s=0.4, cmap="viridis"); ax[0].scatter(xs[~cm], ys[~cm], c="#bbbbbb", s=0.2)
ax[0].set_aspect("equal"); ax[0].set_title("(a) 교내 도로 |경사| [%] (회색 = 지하)"); ax[0].set_xticks([]); ax[0].set_yticks([])
plt.colorbar(sc, ax=ax[0], fraction=0.04, pad=0.01)
sc2 = ax[1].scatter(xs, ys, c=zs, s=0.4, cmap="terrain"); ax[1].set_aspect("equal"); ax[1].set_title("(b) 노면 높이 z [m] (광장 노면 = 0)")
ax[1].set_xticks([]); ax[1].set_yticks([]); plt.colorbar(sc2, ax=ax[1], fraction=0.04, pad=0.01)
cats = ["campus", "B1_floor", "B2_floor", "B3_floor", "ramp"]; names = ["교내", "B1 통로", "B2 통로", "B3 통로", "층간 경사로"]
labs = ["<1", "1-3", "3-6", "6-10", ">10"]; cols = ["#d9ecd0", "#a6d49a", "#f2d16b", "#f09a4a", "#c8453b"]
H = []
for c in cats:
    if c == "ramp":
        g = gs[np.char.endswith(cs.astype(str), "_ramp")]; h = np.histogram(g, [0, 1, 3, 6, 10, 1e9])[0] / len(g)
    else: h = [S[c]["hist"][k] for k in labs]
    H.append(np.array(h))
left = np.zeros(len(cats))
for j, lb in enumerate(labs):
    v = np.array([h[j] for h in H]) * 100; ax[2].barh(names, v, left=left, color=cols[j], label=lb + " %"); left += v
ax[2].invert_yaxis(); ax[2].set_xlabel("길이 비율 [%]"); ax[2].set_title("(c) 경사 구간 분포"); ax[2].legend(fontsize=6, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.78), frameon=False)
fig.tight_layout(); fig.savefig(F + "/fig14_grade.pdf", bbox_inches="tight"); fig.savefig(F + "/fig14_grade.png", dpi=300, bbox_inches="tight")
print("saved fig14_grade", {c: len(gs[cs == c]) for c in set(cs)})
