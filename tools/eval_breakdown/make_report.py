# 수정(2026-12-01): 새 파일 — eval_breakdown 산출(json)을 모아 3 시드 평균 ± 표준편차 표(markdown 조각)와 그림(PNG+PDF)을 만든다.
#   그림: docs/figures/eval_20261201/, 표 조각: results/eval_breakdown_20261201/tables_autogen.md, 요약: summary.json
#   팔레트: dataviz 기준 범주 팔레트(색각 이상 검증된 순서) 앞 슬롯 고정 배정. 값 없는 칸 = 빗금 빈 막대 + 'TBD'.
import glob, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, OUT_ROOT, NUSC_WEATHERS, B2D_WEATHERS

FIG = os.path.join(ROOT, "docs", "figures", "eval_20261201")
NU = os.path.join(OUT_ROOT, "nusc")
# 모델별 고정 색(순위가 아니라 실체에 붙임). 범주 팔레트 slot 1..6
COL = {"HiP-AD (paper)": "#8c8c8c", "LiDAR token": "#257de0", "Radar token": "#f47230", "Language final": "#00b894",
       "Language+DN": "#6a4ce2", "+C2": "#ee7fac", "Language final, gate x0": "#f2a600",
       "Fold A": "#257de0", "Fold B": "#f47230", "Mean A/B": "#00b894", "GRPO final": "#00b894", "MCMC SFT": "#6a4ce2"}
GROUPS = {"LiDAR token": "lidar", "Radar token": "radar", "Language final": "lang_final", "Language+DN": "lang_dn"}
HIPAD = {"mAP": 0.424, "NDS": 0.535, "map_mAP": 0.571, "AMOTA": 0.406, "L2_avg": 0.56, "col_avg": 0.07,
         "L2_1s": 0.28, "L2_2s": 0.53, "L2_3s": 0.87, "col_1s": 0.01, "col_2s": 0.05, "col_3s": 0.15}


def jl(p):
    return json.load(open(p)) if os.path.exists(p) else None


def seeds(prefix, fname, getter, n=3):
    v = []
    for s in range(n):
        d = jl(os.path.join(NU, f"{prefix}_s{s}", fname))
        if d is None:
            return None
        x = getter(d)
        if x is None:
            return None
        v.append(x)
    return v


def ms(v):
    if v is None:
        return None
    return (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, v)


METRICS = {  # 이름 → (파일, getter(full), getter(weather w), getter(motion g))
    "mAP": ("det.json", lambda d: d["full"]["mAP"], lambda d, w: d["weather"][w]["mAP"], lambda d, g: d["motion"][g]["mAP"]),
    "NDS": ("det.json", lambda d: d["full"]["NDS"], lambda d, w: d["weather"][w]["NDS"], lambda d, g: d["motion"][g]["NDS"]),
    "mATE": ("det.json", lambda d: d["full"]["tp_errors"]["trans_err"], lambda d, w: d["weather"][w]["tp_errors"]["trans_err"], lambda d, g: d["motion"][g]["tp_errors"]["trans_err"]),
    "mAOE": ("det.json", lambda d: d["full"]["tp_errors"]["orient_err"], lambda d, w: d["weather"][w]["tp_errors"]["orient_err"], lambda d, g: d["motion"][g]["tp_errors"]["orient_err"]),
    "mAVE": ("det.json", lambda d: d["full"]["tp_errors"]["vel_err"], lambda d, w: d["weather"][w]["tp_errors"]["vel_err"], lambda d, g: d["motion"][g]["tp_errors"]["vel_err"]),
    "map_mAP": ("map_weather.json", lambda d: d["full"]["mAP"], lambda d, w: d["weather"][w]["mAP"], None),
    "AMOTA": ("track_weather_relink.json", lambda d: d["full"]["amota_devkit"], lambda d, w: d["weather"][w]["amota"], None),
    "L2_avg": ("plan.json", lambda d: d["L2"]["avg"], lambda d, w: d["weather"][w]["L2"]["avg"], None),
    "col_avg": ("plan.json", lambda d: d["obj_box_col_pct"]["all"]["avg"], lambda d, w: d["weather"][w]["obj_box_col_pct"]["all"]["avg"],
                lambda d, g: d["obj_box_col_pct"][g]["avg"]),
}


def collect():
    S = {"nusc": {}, "nusc_weather": {}, "nusc_motion": {}, "nusc_gate0": {}}
    for lab, pre in GROUPS.items():
        S["nusc"][lab] = {m: ms(seeds(pre, f, g)) for m, (f, g, _, _) in METRICS.items()}
        S["nusc_weather"][lab] = {m: {w: ms(seeds(pre, f, lambda d, gw=gw, w=w: gw(d, w))) for w in NUSC_WEATHERS}
                                  for m, (f, _, gw, _) in METRICS.items()}
        S["nusc_motion"][lab] = {m: {g: ms(seeds(pre, f, lambda d, gm=gm, g=g: gm(d, g))) for g in ("dynamic", "static", "unknown")}
                                 for m, (f, _, _, gm) in METRICS.items() if gm is not None}
    for m, (f, g, gw, gm) in METRICS.items():
        d = jl(os.path.join(NU, "lang_final_gate0_s0", f))
        S["nusc_gate0"][m] = None if d is None else {"full": g(d), "weather": {w: gw(d, w) for w in NUSC_WEATHERS},
                                                      "motion": ({k: gm(d, k) for k in ("dynamic", "static", "unknown")} if gm else None)}
    S["b2d"] = jl(os.path.join(OUT_ROOT, "b2d", "closedloop_220.json"))
    S["navsim"] = jl(os.path.join(OUT_ROOT, "navsim", "navsim_breakdown.json"))
    return S


def fmt(x, nd=4, pct=False):
    if x is None:
        return "[TBD: 계산 중]"
    m, s, _ = x
    return f"{m:.{nd}f} ± {s:.{nd}f}"


def bar_panel(ax, labels, vals, errs, colors, title, tbd_label="TBD", ylim=None, fmtv="{:.3f}"):
    xs = np.arange(len(labels))
    top = max([v for v in vals if v is not None] or [1])
    for i, (v, e, c) in enumerate(zip(vals, errs, colors)):
        if v is None:
            ax.bar(i, top * 0.6, width=0.7, facecolor="none", edgecolor=c, hatch="///", linewidth=1)
            ax.text(i, top * 0.62, tbd_label, ha="center", va="bottom", fontsize=7, color="#444")
        else:
            ax.bar(i, v, width=0.7, color=c, edgecolor="white", linewidth=1)
            if e:
                ax.errorbar(i, v, yerr=e, color="#333", capsize=2, lw=1)
            ax.text(i, v, fmtv.format(v), ha="center", va="bottom", fontsize=6.5, color="#222")
    ax.set_xticks(xs); ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=7)
    ax.set_title(title, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="#e5e5e5", lw=0.6); ax.set_axisbelow(True)
    if ylim:
        ax.set_ylim(*ylim)


def grouped(ax, groups, series, data, title, fmtv="{:.3f}", tbd=None):
    """groups: x 범주, series: 막대 계열, data[series][group] = (m, s) or None."""
    n = len(series); w = 0.8 / n; xs = np.arange(len(groups))
    vals = [d[0] for s_ in series for d in [data[s_].get(g) for g in groups] if d]
    top = max(vals) if vals else 1
    for j, s_ in enumerate(series):
        for i, g in enumerate(groups):
            d = data[s_].get(g); x = i - 0.4 + w * (j + 0.5)
            if d is None:
                ax.bar(x, top * 0.5, width=w * 0.92, facecolor="none", edgecolor=COL[s_], hatch="///", lw=0.8)
                ax.text(x, top * 0.52, tbd or "TBD", ha="center", va="bottom", fontsize=5.5, rotation=90, color="#444")
            else:
                ax.bar(x, d[0], width=w * 0.92, color=COL[s_], edgecolor="white", lw=0.8, label=s_ if i == 0 else None)
                if d[1]:
                    ax.errorbar(x, d[0], yerr=d[1], color="#333", capsize=1.5, lw=0.8)
    ax.set_xticks(xs); ax.set_xticklabels(groups, fontsize=7.5)
    ax.set_title(title, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="#e5e5e5", lw=0.6); ax.set_axisbelow(True)


def figlegend(fig, ax):
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, -0.06), ncol=len(l), frameon=False, fontsize=8)


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=200, bbox_inches="tight")
    fig.savefig(os.path.join(FIG, name + ".pdf"), bbox_inches="tight")
    plt.close(fig)


def figures(S):
    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans"})
    # 1. nuScenes 모델 × 지표 (확정 모델만)
    models = ["HiP-AD (paper)", "LiDAR token", "Radar token", "Language final"]
    mets = [("mAP", "Detection mAP ↑"), ("NDS", "NDS ↑"), ("map_mAP", "Map mAP ↑"), ("AMOTA", "AMOTA ↑"),
            ("L2_avg", "Plan L2 avg (m) ↓"), ("col_avg", "Collision avg (%) ↓")]
    fig, axs = plt.subplots(1, 6, figsize=(15, 3.0))
    for ax, (m, t) in zip(axs, mets):
        v, e = [], []
        for md in models:
            if md == "HiP-AD (paper)":
                v.append(HIPAD[m]); e.append(0)
            else:
                x = S["nusc"][md][m]; v.append(None if x is None else x[0]); e.append(None if x is None else x[1])
        bar_panel(ax, models, v, e, [COL[x] for x in models], t, fmtv="{:.3f}" if m != "col_avg" else "{:.3f}")
    fig.suptitle("nuScenes val — models (3-seed mean ± s.d.; HiP-AD = paper values)", fontsize=10, y=1.03)
    save(fig, "nusc_models")
    # 2. nuScenes 날씨
    ser = ["LiDAR token", "Radar token", "Language final"]
    mets_w = [("mAP", "Detection mAP ↑"), ("NDS", "NDS ↑"), ("map_mAP", "Map mAP ↑"), ("AMOTA", "AMOTA ↑"),
              ("L2_avg", "Plan L2 avg (m) ↓"), ("col_avg", "Collision avg (%) ↓")]
    fig, axs = plt.subplots(2, 3, figsize=(12, 6))
    for ax, (m, t) in zip(axs.flat, mets_w):
        data = {s_: {w: S["nusc_weather"][s_][m][w] for w in NUSC_WEATHERS} for s_ in ser}
        grouped(ax, NUSC_WEATHERS, ser, data, t)
    figlegend(fig, axs.flat[0])
    fig.suptitle("nuScenes val by weather/lighting (Day 4,449 / Rain 968 / Night 602 samples; HiP-AD paper reports no split)", fontsize=10)
    fig.tight_layout(); save(fig, "nusc_weather")
    # 3. nuScenes 동적/정적
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.2))
    for ax, (m, t) in zip(axs, [("mAP", "Detection mAP ↑"), ("NDS", "NDS ↑"), ("mAVE", "mAVE (m/s) ↓"), ("col_avg", "Plan collision avg (%) ↓")]):
        data = {s_: {g: S["nusc_motion"][s_][m][g] for g in ("dynamic", "static")} for s_ in ser}
        grouped(ax, ["dynamic", "static"], ser, data, t)
    figlegend(fig, axs[0])
    fig.suptitle("nuScenes val, dynamic (GT speed ≥ 0.5 m/s) vs static objects", fontsize=10, y=1.03)
    fig.tight_layout(); save(fig, "nusc_dynamic_static")
    # 4. B2D 폐쇄 루프
    B = S["b2d"]
    if B:
        fig, axs = plt.subplots(1, 4, figsize=(12, 3.0))
        hip = {"DS": 86.77, "SR": 69.09, "Efficiency": 203.12, "Comfort": 19.36}
        labs = ["HiP-AD (paper)", "Fold A", "Fold B", "Mean A/B"]
        for ax, (m, t) in zip(axs, [("DS", "Driving Score ↑"), ("SR", "Success Rate (%) ↑"), ("Efficiency", "Efficiency ↑"), ("Comfort", "Comfortness ↑")]):
            v = [hip[m], B["folds"]["A"]["overall"][m], B["folds"]["B"]["overall"][m], B["mean_AB"]["overall"][m]]
            bar_panel(ax, labs, v, [0] * 4, [COL[x] for x in labs], t, fmtv="{:.2f}")
        fig.suptitle("Bench2Drive closed loop, 220 routes (ours: GRPO final, teacher folds A/B)", fontsize=10, y=1.04)
        save(fig, "b2d_closedloop_models")
        # 능력
        fig, ax = plt.subplots(figsize=(8, 3.2))
        abl = ["Merging", "Overtaking", "Emergency_Brake", "Give_Way", "Traffic_Signs"]
        hipab = {"Merging": 50.00, "Overtaking": 84.44, "Emergency_Brake": 83.33, "Give_Way": 40.00, "Traffic_Signs": 72.10}
        ser2 = ["HiP-AD (paper)", "Fold A", "Fold B"]
        w = 0.8 / 3
        for j, s_ in enumerate(ser2):
            for i, a_ in enumerate(abl):
                x = i - 0.4 + w * (j + 0.5)
                if s_ == "HiP-AD (paper)":
                    ax.bar(x, hipab[a_], width=w * 0.92, color=COL[s_], edgecolor="white", label=s_ if i == 0 else None)
                    continue
                r = B["folds"][s_[-1]]["ability"][a_]
                if a_ == "Traffic_Signs":
                    lo, hi = r["lower_bound"], r["upper_bound"]
                    ax.bar(x, hi, width=w * 0.92, facecolor="none", edgecolor=COL[s_], hatch="///", lw=0.8)
                    ax.bar(x, lo, width=w * 0.92, color=COL[s_], edgecolor="white", label=None)
                    ax.text(x, hi, "range", ha="center", va="bottom", fontsize=5.5, rotation=90)
                else:
                    ax.bar(x, r["SR"], width=w * 0.92, color=COL[s_], edgecolor="white", label=s_ if i == 0 else None)
        ax.set_xticks(range(len(abl))); ax.set_xticklabels([a.replace("_", " ") for a in abl], fontsize=8)
        ax.set_ylabel("Ability success (%)"); ax.legend(fontsize=7, frameon=False, ncol=3)
        ax.set_title("Bench2Drive multi-ability (Traffic Signs: solid = lower bound, hatched = upper bound; needs CARLA map for exact)", fontsize=8)
        ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="#e5e5e5", lw=0.6); ax.set_axisbelow(True)
        save(fig, "b2d_ability")
        # 날씨
        fig, axs = plt.subplots(1, 3, figsize=(12, 3.2))
        labsW = [f"{w}\n(n={B['folds']['A']['weather'][w]['n_routes']})" for w in B2D_WEATHERS]
        for ax, (m, t) in zip(axs, [("DS", "Driving Score ↑"), ("SR", "Success Rate (%) ↑"), ("Comfort", "Comfortness ↑")]):
            data = {s_: {lw: (B["folds"][s_[-1]]["weather"][w][m], 0) for lw, w in zip(labsW, B2D_WEATHERS)} for s_ in ("Fold A", "Fold B")}
            grouped(ax, labsW, ["Fold A", "Fold B"], data, t)
        figlegend(fig, axs[0])
        fig.suptitle("Bench2Drive closed loop by route weather (Night: sun<0°, Rain: precip≥30, Fog: fog≥50, else Clear)", fontsize=10, y=1.04)
        fig.tight_layout(); save(fig, "b2d_weather")
        # 충돌
        fig, axs = plt.subplots(1, 2, figsize=(10, 3.2))
        cats = ["overall"] + B2D_WEATHERS
        for ax, (k, t) in zip(axs, [("col_dynamic", "Collisions with vehicles/pedestrians (count)"), ("col_static", "Collisions with layout/static objects (count)")]):
            data = {s_: {c: ((B["folds"][s_[-1]]["overall"] if c == "overall" else B["folds"][s_[-1]]["weather"][c])[k], 0) for c in cats}
                    for s_ in ("Fold A", "Fold B")}
            grouped(ax, cats, ["Fold A", "Fold B"], data, t)
        figlegend(fig, axs[0])
        fig.suptitle("Bench2Drive closed loop collisions, dynamic agents vs static layout (220 routes)", fontsize=10, y=1.04)
        fig.tight_layout(); save(fig, "b2d_collisions")
    # 5. NAVSIM
    N = S["navsim"]
    if N:
        fig, axs = plt.subplots(1, 2, figsize=(12, 3.2), gridspec_kw={"width_ratios": [3, 1.2]})
        keys = ["no_at_fault_collisions", "drivable_area_compliance", "driving_direction_compliance", "traffic_light_compliance",
                "ego_progress", "time_to_collision_within_bound", "lane_keeping", "history_comfort", "two_frame_extended_comfort"]
        short = ["NC", "DAC", "DDC", "TLC", "EP", "TTC", "LK", "HC", "EC"]
        v = []; e = []
        for k in keys:
            x = [N["seeds"][str(s)]["navtest"]["lighting"]["Day"][k] for s in range(3)]
            v.append(np.mean(x)); e.append(np.std(x, ddof=1))
        ep = [N["seeds"][str(s)]["navtest"]["EPDMS"] for s in range(3)]
        bar_panel(axs[0], short + ["EPDMS"], v + [np.mean(ep)], e + [np.std(ep, ddof=1)], ["#00b894"] * 9 + ["#257de0"],
                  "navtest final (3 seeds): sub-scores and EPDMS", fmtv="{:.1f}", ylim=(80, 101))
        a = np.array([[N["seeds"][str(s)]["navtest"]["nc_split"]["NC0_agent"], N["seeds"][str(s)]["navtest"]["nc_split"]["NC05_static_only"]] for s in range(3)])
        h = np.array([[N["seeds"][str(s)]["navhard"]["nc_split_stage2"]["NC0_agent"], N["seeds"][str(s)]["navhard"]["nc_split_stage2"]["NC05_static_only"]] for s in range(3)])
        data = {"Language final": {"navtest\nagent": (a[:, 0].mean(), a[:, 0].std(ddof=1)), "navtest\nstatic": (a[:, 1].mean(), a[:, 1].std(ddof=1))}}
        grouped(axs[1], ["navtest\nagent", "navtest\nstatic"], ["Language final"], data, "NC failures (tokens)", fmtv="{:.0f}")
        fig.suptitle("NAVSIM final (EPDMS 90.60 / navhard 35.35). Weather: not in metadata; lighting: all navtest tokens daytime (sun ≥ 17°)", fontsize=9, y=1.04)
        fig.tight_layout(); save(fig, "navsim_final")
    # 6. 관문 대기(본문 제외) — 언어+DN, +C2
    fig, axs = plt.subplots(1, 6, figsize=(15, 3.0))
    models = ["Language final", "Language+DN", "+C2"]
    for ax, (m, t) in zip(axs, mets):
        v, e = [], []
        for md in models:
            x = S["nusc"].get(md, {}).get(m) if md in S["nusc"] else None
            v.append(None if x is None else x[0]); e.append(None if x is None else x[1])
        bar_panel(ax, models, v, e, [COL[x] for x in models], t)
    fig.suptitle("PENDING (not in thesis body): Language+DN (final designation pending), +C2 (gate pending) — nuScenes val", fontsize=10, y=1.03)
    save(fig, "pending_nusc")


def main():
    S = collect()
    def conv(o):
        if isinstance(o, tuple):
            return {"mean": o[0], "std": o[1], "seeds": o[2]}
        if isinstance(o, dict):
            return {k: conv(v) for k, v in o.items()}
        return o
    json.dump(conv({k: v for k, v in S.items() if k not in ("b2d", "navsim")}), open(os.path.join(OUT_ROOT, "summary_nusc.json"), "w"), indent=1)
    figures(S)
    print("그림:", sorted(os.listdir(FIG)))



# ---------------- markdown 표 조각 ----------------
SRC_NUSC = {"LiDAR token": "results/eval_hipad_nusc_token_lidar_e3_nuim_stage3_sft_mcmc_s{0,1,2}_ema_det_sel",
            "Radar token": "results/eval_hipad_nusc_token_radar_e3_nuim_stage3_sft_mcmc_s{0,1,2}_ema_det_sel",
            "Language final": "results/eval_prevfinal_m{0,1,2}_ema_det_sel",
            "Language+DN": "results/eval_hipad_nusc_dnfinal_lang_stage3_sft_mcmc_s{0,1,2}_ema_det_sel"}
KO = {"LiDAR token": "LiDAR 토큰", "Radar token": "레이더 토큰", "Language final": "언어 최종", "Language+DN": "언어+DN"}
BD = "results/eval_breakdown_20261201/nusc"


def f4(x, nd=4):
    return "[TBD: 계산 중]" if x is None else f"{x[0]:.{nd}f} ± {x[1]:.{nd}f}"


def tables(S):
    L = []
    W = NUSC_WEATHERS
    def nus_main(models, status):
        L.append("| 모델 | 상태 | 검출 mAP | NDS | mATE | mAOE | mAVE | 지도 mAP | AMOTA | L2 avg (m) | 충돌 avg (%) | 근거 |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for md in models:
            x = S["nusc"][md]
            L.append(f"| {KO[md]} | {status} | " + " | ".join(f4(x[m]) for m in ("mAP", "NDS", "mATE", "mAOE", "mAVE")) + " | " +
                     " | ".join([f4(x["map_mAP"]), f4(x["AMOTA"]), f4(x["L2_avg"]), f4(x["col_avg"], 3)]) +
                     f" | 결과 `{SRC_NUSC[md]}/{{metrics_summary.json, planning_nusc.json, tracking/}}`, 지도 `{BD}/<모델>_s*/map_weather.json`(로그 mAP_normal 재현) |")
    L.append("<!-- nusc_main -->")
    nus_main(["LiDAR token", "Radar token", "Language final"], "적용 확정")
    L.append(""); L.append("<!-- nusc_main_pending -->")
    nus_main(["Language+DN"], "관문 대기(최종 지정 전)")
    for grp_name, models, status in (("nusc_weather", ["LiDAR token", "Radar token", "Language final"], "적용 확정"),
                                     ("nusc_weather_pending", ["Language+DN"], "관문 대기")):
        L.append(""); L.append(f"<!-- {grp_name} -->")
        L.append("| 모델 | 상태 | 날씨 | 검출 mAP | NDS | mAVE | 지도 mAP | AMOTA | L2 avg (m) | 충돌 avg (%) |")
        L.append("|---|---|---|---|---|---|---|---|---|---|")
        for md in models:
            for w in W:
                x = S["nusc_weather"][md]
                L.append(f"| {KO[md]} | {status} | {w} | " + " | ".join(f4(x[m][w]) for m in ("mAP", "NDS", "mAVE", "map_mAP", "AMOTA", "L2_avg")) +
                         f" | {f4(x['col_avg'][w], 3)} |")
    for grp_name, models, status in (("nusc_motion", ["LiDAR token", "Radar token", "Language final"], "적용 확정"),
                                     ("nusc_motion_pending", ["Language+DN"], "관문 대기")):
        L.append(""); L.append(f"<!-- {grp_name} -->")
        L.append("| 모델 | 상태 | 그룹 | 검출 mAP | NDS | mATE | mAOE | mAVE | 계획 충돌 avg (%) |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for md in models:
            for g in ("dynamic", "static", "unknown"):
                x = S["nusc_motion"][md]
                L.append(f"| {KO[md]} | {status} | {g} | " + " | ".join(f4(x[m][g]) for m in ("mAP", "NDS", "mATE", "mAOE", "mAVE")) +
                         f" | {f4(x['col_avg'][g], 3)} |")
    # gate0
    L.append(""); L.append("<!-- nusc_gate0 -->")
    G0 = S["nusc_gate0"]
    def g0(m, k=None, sub=None):
        d = G0.get(m)
        if d is None:
            return "[TBD: 계산 중]"
        v = d["full"] if k is None else d[k][sub]
        return "–" if v is None else f"{v:.4f}"
    def one(m, s, k=None, sub=None):
        d = jl(os.path.join(NU, f"lang_final_s{s}", METRICS[m][0]))
        if d is None:
            return "[TBD: 계산 중]"
        v = METRICS[m][1](d) if k is None else (METRICS[m][2](d, sub) if k == "weather" else METRICS[m][3](d, sub))
        return "–" if v is None else f"{v:.4f}"
    L.append("| 구분 | 검출 mAP (켬 → ×0) | NDS | mAVE | 지도 mAP | L2 avg (m) | 충돌 avg (%) |")
    L.append("|---|---|---|---|---|---|---|")
    rows = [("전체", None, None)] + [(w, "weather", w) for w in W] + [(g, "motion", g) for g in ("dynamic", "static")]
    for lab, k, sub in rows:
        cells = []
        for m in ("mAP", "NDS", "mAVE", "map_mAP", "L2_avg", "col_avg"):
            if k == "motion" and METRICS[m][3] is None:
                cells.append("–"); continue
            cells.append(f"{one(m, 0, k, sub)} → {g0(m, k, sub)}")
        L.append(f"| {lab} | " + " | ".join(cells) + " |")
    open(os.path.join(OUT_ROOT, "tables_autogen.md"), "w").write("\n".join(L) + "\n")
    print("표 조각:", os.path.join(OUT_ROOT, "tables_autogen.md"))


_main0 = main
def main():  # noqa: F811
    _main0()
    tables(collect())


if __name__ == "__main__":
    main()
