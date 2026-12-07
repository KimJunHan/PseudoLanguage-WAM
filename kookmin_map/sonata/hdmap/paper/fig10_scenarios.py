"""S8–S9 그림·수치 (국민대 CARLA 시나리오 · 잔차 RL · StradVision 캠퍼스 실험).  호스트에서: python3 sonata/hdmap/paper/fig10_scenarios.py
입력: rl/runs_v6/*/eval.json, rl/runs_v6/diag_modes.json(있으면), logs/p1k*.csv, logs/p4_summary*.txt → figs/fig10–13 *.pdf|png, stats_scen.json"""
import glob, json, os, re
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

D = os.path.dirname(os.path.abspath(__file__)); F = f"{D}/figs"; R = os.path.abspath(f"{D}/../../..")
font_manager.fontManager.addfont(f"{D}/fonts/NanumGothic.ttf")
plt.rcParams.update({"font.family": "NanumGothic", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.unicode_minus": False})
C1, C2, C3, C4, INK = "#2a78d6", "#eb6834", "#1baf7a", "#8a5cd1", "#52514e"
KINDS = ["ped_occluded", "bike_occluded", "scooter_cutin", "ped_dart", "moto_cross", "construction", "construction_closure", "parked_clear"]
KN = ["가려진 보행자", "가려진 자전거", "킥보드 끼어들기", "보행자 튀어나옴", "오토바이 횡단", "공사 구간", "차로 폐쇄", "주차 차량 통과"]
VARS = [("base", "PID 기본"), ("sac", "SAC 잔차"), ("ppo", "PPO 잔차"), ("ppo+cur", "+cur"), ("ppo+gate", "+gate"), ("ppo+occl", "+occl"),
        ("ppo+klag", "+klag"), ("ppo+lag", "+lag"), ("ppo+rlag", "+rlag"), ("ppo+occl+rlag", "+occl+rlag"), ("ppo+occl+post+rlag", "+occl+rlag+post")]


def save(fig, name):
    fig.savefig(f"{F}/{name}.pdf", bbox_inches="tight"); fig.savefig(f"{F}/{name}.png", dpi=300, bbox_inches="tight"); plt.close(fig)


# ---------- RL 결과 집계
S = {"rl": {}}
for v, _ in VARS:
    E = [json.load(open(p)) for p in sorted(glob.glob(f"{R}/rl/runs_v6/{v}_s[0-9]/eval.json"))]
    if not E: continue
    S["rl"][v] = dict(n=len(E), sr=[e["_all"]["sr"] for e in E], coll=[e["_all"]["coll"] for e in E], cost=[e["_all"].get("cost", float("nan")) for e in E],
                      kind={k: float(np.mean([e[k]["sr"] for e in E])) for k in KINDS})
from scipy import stats as sst  # noqa: E402
for v, r in S["rl"].items():
    if v not in ("ppo", "base") and len(r["sr"]) > 1: r["p"] = float(sst.ttest_ind(r["sr"], S["rl"]["ppo"]["sr"], equal_var=False).pvalue)
# CARLA 국민대 3D 폐루프 (rl/carla_rl_eval.py → logs/carla_rl/<정책>_s<시드>.csv): 정책별(시드 합침) · 시나리오별
CR = {}
for p in sorted(glob.glob(f"{R}/logs/carla_rl/*.csv")):
    d = pd.read_csv(p); fam = re.sub(r"_s\d+$", "", os.path.basename(p)[:-4])
    CR.setdefault(fam, []).append(d)
if CR:
    S["carla"] = {}
    for fam, L in CR.items():
        d = pd.concat(L); S["carla"][fam] = dict(n=int(len(d)), seeds=len(L), sr=float(d.success.mean()), coll=float(d.collided.mean()),
                                                 pred_err=float(d.pred_err_mean.mean()), kind={k: float(d[d.kind == k].success.mean()) for k in KINDS if (d.kind == k).any()},
                                                 kcoll={k: float(d[d.kind == k].collided.mean()) for k in KINDS if (d.kind == k).any()})
if os.path.exists(f"{R}/rl/runs_v6/diag_modes.json"): S["diag"] = json.load(open(f"{R}/rl/runs_v6/diag_modes.json"))

# Fig 10: 변형별 성공률·충돌률 + 시나리오별 성공률 히트맵
vs = [(v, n) for v, n in VARS if v in S["rl"]]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw=dict(width_ratios=[1.15, 1]))
x = np.arange(len(vs)); m = [np.mean(S["rl"][v]["sr"]) * 100 for v, _ in vs]; sd = [np.std(S["rl"][v]["sr"]) * 100 for v, _ in vs]
cols = [C3 if v == "ppo+occl+post+rlag" else C2 if v in ("ppo+rlag", "ppo+occl+rlag", "ppo+lag") else ("#b8b6b0" if v in ("base", "sac") else C1) for v, _ in vs]
a1.bar(x, m, yerr=sd, color=cols, width=0.68, capsize=2, error_kw=dict(lw=0.8))
a1.axhline(np.mean(S["rl"]["ppo"]["sr"]) * 100, color=INK, lw=0.8, ls="--")
ax2 = a1.twinx(); ax2.plot(x, [np.mean(S["rl"][v]["coll"]) * 100 for v, _ in vs], "o", color=C4, ms=3.5); ax2.set_ylabel("충돌률 [%] (보라 점)", color=C4); ax2.set_ylim(0, 30); ax2.grid(False)
a1.set_xticks(x, [n for _, n in vs], rotation=40, ha="right"); a1.set_ylabel("평균 성공률 [%]"); a1.set_ylim(0, 80)
a1.set_title("(a) 변형별 성공률 (막대: 시드 평균±표준편차)", loc="left", fontsize=8)
hv = [v for v in ("base", "ppo", "ppo+lag", "ppo+occl+rlag", "ppo+occl+post+rlag") if v in S["rl"]]
M = np.array([[S["rl"][v]["kind"][k] * 100 for v in hv] for k in KINDS])
im = a2.imshow(M, cmap="Blues", vmin=0, vmax=100, aspect="auto")
for i in range(M.shape[0]):
    for j in range(M.shape[1]): a2.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=7, color="white" if M[i, j] > 60 else "black")
a2.set_xticks(range(len(hv)), [dict(VARS)[v] for v in hv], rotation=20, ha="right"); a2.set_yticks(range(len(KN)), KN); a2.grid(False)
a2.set_title("(b) 시나리오별 성공률 [%]", loc="left", fontsize=8)
fig.tight_layout(); save(fig, "fig10_rl_ablation")

# Fig 11: 공사·폐쇄 기준 운전의 cost 실현 가능성 (rl/_scripted_cost.py, t_limit 60 s, 개선된 대기 전문가)
EXP = {"ttc": {45: (0.60, 22.37, 1.00, 35.63), 80: (0.43, 11.93, 0.77, 26.87), 120: (0.10, 2.17, 0.37, 11.80)},
       "rss": {45: (0.60, 16.03, 1.00, 23.53), 80: (0.43, 9.77, 0.77, 19.20), 120: (0.10, 2.20, 0.37, 8.67)}}
S["expert"] = EXP
fig, ax = plt.subplots(figsize=(3.6, 2.5))
for cv, col, mk in (("ttc", C1, "o"), ("rss", C2, "s")):
    for kix, (lab, ls) in enumerate((("공사", "-"), ("폐쇄", "--"))):
        pts = [(EXP[cv][w][2 * kix + 1], EXP[cv][w][2 * kix] * 100) for w in (45, 80, 120)]
        ax.plot(*zip(*pts), ls, marker=mk, color=col, ms=4, lw=1.2, label=f"{lab} · {cv.upper()} cost")
        for (cx, sy), w in zip(pts, (45, 80, 120)): ax.annotate(f"{w}m", (cx, sy), fontsize=6, xytext=(3, 2), textcoords="offset points")
ax.axvline(2, color=INK, lw=0.8, ls=":"); ax.text(2.3, 5, "예산 2", fontsize=7, color=INK)
ax.set_xlabel("에피소드 cost (기준 운전)"); ax.set_ylabel("성공률 [%]"); ax.legend(frameon=False, fontsize=6.5); ax.set_ylim(0, 105)
save(fig, "fig11_construction_cost")

# Fig 12: 문제 1 — 소나타 리그 Ẑ/Z 거리별 (A, B, vcam, vcam+보정)
d = pd.read_csv(f"{R}/logs/p1k.csv"); v = pd.read_csv(f"{R}/logs/p1k_vcam.csv")
bins = [0, 15, 25, 35, 45, 61]; ctr = [(a + b) / 2 for a, b in zip(bins[:-1], bins[1:])]
def by(df): return df.groupby(pd.cut(df.gt_depth, bins), observed=False).ratio.mean().to_numpy()
sa = d[(d.rig == "sonata") & (d.cond == "A") & d.ratio.notna()]; sb = d[(d.rig == "sonata") & (d.cond == "B") & d.ratio.notna()]
va = v[(v.cond == "A") & v.ratio.notna()].copy(); va["sid"] = va.road + va.site.astype(str); corr = pd.Series(index=va.index, dtype=float)
for s_ in va.sid.unique():
    t = va[va.sid != s_]; b_, a_ = np.polyfit(t.det_depth, t.ratio, 1); te = va[va.sid == s_]; corr[te.index] = te.det_depth / (a_ + b_ * te.det_depth) / te.gt_depth
vc = va.assign(ratio=corr)
S["p1"] = {k: dict(bias=float(df.ratio.mean() - 1), mae=float((df.ratio - 1).abs().mean()), n=int(len(df))) for k, df in
           (("sonata_A", sa), ("sonata_B", sb), ("vcam_A", va), ("vcam_A_corr", vc))}
fig, ax = plt.subplots(figsize=(3.6, 2.4))
for df, lab, col in ((sa, "소나타 · 기본 calib (A)", "#b8b6b0"), (sb, "소나타 · 실제 calib (B)", C1), (va, "학습 화각 크롭 (vcam, A)", C3), (vc, "vcam + 거리 보정 (LOSO)", C2)):
    ax.plot(ctr, by(df), "-o", ms=3, lw=1.4, color=col, label=lab)
ax.axhspan(0.95, 1.05, color="#1baf7a", alpha=0.08); ax.axhline(1, color=INK, lw=0.7)
ax.set_xlabel("실제 거리 [m]"); ax.set_ylabel("추정 거리 / 실제 거리"); ax.legend(frameon=False, fontsize=6.5, loc="upper right"); ax.set_ylim(0.85, 1.3)
save(fig, "fig12_p1_vcam")

# Fig 13: 문제 4 — 라벨러 간 유해 불일치 (정책 A 이진 vs B Ignore 띠)
def curves(path):
    t = open(path).read(); out = {}
    for key in ("A", "B"):
        line = [l for l in t.splitlines() if l.startswith(key + ":")][0]
        out[key] = [(float(a), float(b)) for a, b in re.findall(r"σ=([\d.]+):([\d.]+)%", line)]
    return out
P4 = {n: curves(f"{R}/logs/{f}") for n, f in (("Town05", "p4_summary.txt"), ("캠퍼스 평지", "p4_summary_kflat.txt"), ("캠퍼스 주차장", "p4_summary_kgarage.txt"))}
S["p4"] = P4
fig, ax = plt.subplots(figsize=(3.6, 2.4))
for (n, c), col in zip(P4.items(), ("#b8b6b0", C1, C2)):
    ax.plot(*zip(*c["A"]), "-", color=col, lw=1.4, label=f"{n} · 이진(A)"); ax.plot(*zip(*c["B"]), "--", color=col, lw=1.4, label=f"{n} · Ignore 띠(B)")
ax.set_xlabel("라벨러의 가시율 판단 잡음 σ"); ax.set_ylabel("GT↔배경 뒤집힘 [%]"); ax.legend(frameon=False, fontsize=6, ncol=2)
save(fig, "fig13_p4_policy")
json.dump(S, open(f"{D}/stats_scen.json", "w"), indent=1, ensure_ascii=False)
print("saved fig10–13, stats_scen.json")
