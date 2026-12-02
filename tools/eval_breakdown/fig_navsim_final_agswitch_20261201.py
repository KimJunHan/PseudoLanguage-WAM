# 신규(2026-12-01): NAVSIM 최종 그림 — 새 최종(agswitch, 91.08/36.03) 기준, 수정 전(90.60/35.35)은 연한 보조 막대. 청색 팔레트.
#   데이터: results/navsim_epdms91_20261130/apply/compare.json(하위 점수), results/eval_breakdown_20261201/navsim/nc_split_agswitch.json(NC 종류).
#   출력: docs/figures/eval_20261201/navsim_final_agswitch.{pdf,png}. 원 그림 navsim_final(수정 전)은 그대로 둔다.
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "/home1/irteam/data-vol1/src/HiP-AD"
C = json.load(open(f"{R}/results/navsim_epdms91_20261130/apply/compare.json"))["navtest"]
N = json.load(open(f"{R}/results/eval_breakdown_20261201/navsim/nc_split_agswitch.json"))
K = [("NC", "no_at_fault_collisions"), ("DAC", "drivable_area_compliance"), ("DDC", "driving_direction_compliance"),
     ("TLC", "traffic_light_compliance"), ("EP", "ego_progress"), ("TTC", "time_to_collision_within_bound"),
     ("LK", "lane_keeping"), ("HC", "history_comfort"), ("EC", "two_frame_extended_comfort"), ("EPDMS", "score")]
NAVY, PALE = "#0B2E59", "#A9C6EA"
def ms(v, k):
    a = np.array([C[f"s{s}"][v][k] for s in range(3)]); return a.mean(), a.std(ddof=1)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw={"width_ratios": [2.6, 1]})
x = np.arange(len(K)); w = 0.38
for off, v, col, lab in ((-w / 2, "old", PALE, "before fix (90.60)"), (w / 2, "new", NAVY, "final (91.08)")):
    m = [ms(v, k)[0] for _, k in K]; e = [ms(v, k)[1] for _, k in K]
    a1.bar(x + off, m, w, yerr=e, color=col, capsize=2, label=lab, error_kw=dict(lw=0.8))
    if v == "new":
        for xi, mi in zip(x, m): a1.text(xi + off, mi + 0.15, f"{mi:.2f}", ha="center", va="bottom", fontsize=7.5)
a1.set_xticks(x, [k for k, _ in K]); a1.set_ylim(80, 104); a1.set_title("navtest (3 seeds): sub-scores and EPDMS", fontsize=10)
a1.legend(fontsize=8, frameon=False, loc="upper left", ncol=2); a1.grid(axis="y", alpha=0.3); a1.spines[["top", "right"]].set_visible(False)
labs = ["agent\n(NC = 0)", "static only\n(NC = 0.5)"]; xs = np.arange(2)
for off, tag, col, lab in ((-w / 2, "switch", PALE, "before fix"), (w / 2, "agswitch", NAVY, "final")):
    v = np.array([[N[tag][str(s)]["navtest"][k] for k in ("NC0", "NC05")] for s in range(3)])
    a2.bar(xs + off, v.mean(0), w, yerr=v.std(0, ddof=1), color=col, capsize=2, label=lab, error_kw=dict(lw=0.8))
    for xi, mi in zip(xs, v.mean(0)): a2.text(xi + off, mi + 2, f"{mi:.1f}", ha="center", va="bottom", fontsize=7.5)
a2.set_xticks(xs, labs); a2.set_title("navtest NC failures (tokens)", fontsize=10); a2.legend(fontsize=8, frameon=False)
a2.grid(axis="y", alpha=0.3); a2.spines[["top", "right"]].set_visible(False)
fig.suptitle("NAVSIM final (navtest 91.08 / navhard 36.03; before agent-geometry switch 90.60 / 35.35). Weather: not in metadata; all navtest tokens daytime",
             fontsize=9.5, y=1.02)
fig.tight_layout()
o = f"{R}/docs/figures/eval_20261201/navsim_final_agswitch"
fig.savefig(o + ".pdf", bbox_inches="tight"); fig.savefig(o + ".png", dpi=200, bbox_inches="tight")
