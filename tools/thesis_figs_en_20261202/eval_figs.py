# 수정(2026-12-02): 영문·세리프·무채색 + pptx (사용자 지시)
#   학위논문 평가 세분 그림 9 종(figures/eval_20261201/*.pdf)을 같은 데이터로 다시 그린다.
#   데이터 원천(원 생성기와 동일, 읽기 전용):
#     - tools/eval_breakdown/make_report.py collect()  → nusc_models, nusc_weather, nusc_dynamic_static,
#       b2d_closedloop_models, b2d_ability, b2d_weather, b2d_collisions
#     - tools/eval_breakdown/make_motion_attr_report.py 와 같은 getter → nusc_motion_attr
#     - tools/eval_breakdown/fig_navsim_final_agswitch_20261201.py 와 같은 json → navsim_final_agswitch
#   원 생성기는 고치지 않고 import 만 한다(make_report.main 은 실행하지 않음).
#   실행: /home1/irteam/data-vol1/anaconda3/envs/hipad_bw/bin/python tools/thesis_figs_en_20261202/eval_figs.py
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "eval_breakdown"))
import figstyle as C  # noqa: E402
from figstyle import plt, FS, K, G1, G2, G3, G4, WH, ACC, GE  # noqa: E402
import make_report as R  # noqa: E402  (원 생성기: collect·HIPAD 값만 사용)
from common import B2D_WEATHERS, NUSC_WEATHERS  # noqa: E402  (tools/eval_breakdown/common.py)

UP, DN = "↑", "↓"
RESULTS = {}


# ---------------------------------------------------------------- 공통 격자 그림(막대)
def grid_figure(name, panels, ncols, legend, note=None, cell_h=1.75, width=C.W_FULL, left=0.46, bot=0.30,
                top_t=0.24, legend_h=0.30, note_h=None, xrot=0):
    """panels: dict(title, cats, series=[(name, vals, errs)], ylim, yfmt, vlabels, vfmt, vlabel_series)."""
    nrows = int(np.ceil(len(panels) / ncols))
    nlines = 0 if not note else note.count("\n") + 1
    note_h = note_h if note_h is not None else (0.06 + 0.19 * nlines if note else 0.0)
    H = legend_h + nrows * cell_h + note_h + 0.04
    fig = plt.figure(figsize=(width, H))
    cw = width / ncols
    cells = []
    for i, P in enumerate(panels):
        r, c = divmod(i, ncols)
        x0, y0 = c * cw, legend_h + r * cell_h                          # 위에서부터 inch
        ax = fig.add_axes([(x0 + left) / width, 1 - (y0 + cell_h - bot) / H,
                           (cw - left - 0.06) / width, (cell_h - bot - top_t) / H])
        draw_grouped(ax, P)
        cells.append((x0, y0, cw, cell_h))
    # 범례(위, 한 줄)
    hs = [plt.Rectangle((0, 0), 1, 1, fc=C.STY[n][0], hatch=C.STY[n][1], ec=C.STY[n][2], lw=0.6) for n in legend]
    fig.legend(hs, legend, loc="center", bbox_to_anchor=(0.5, 1 - (legend_h / 2) / H), ncol=len(legend),
               handlelength=1.1, handleheight=0.9, borderaxespad=0)
    if note:
        fig.text(0.06 / width, (note_h - 0.04) / H, note, ha="left", va="top", fontsize=FS)
    lo, hi = C.save(fig, f"eval_20261201/{name}", width)
    plt.close(fig)
    # pptx
    p, s = C.new_pres(width, H)
    items = [(n, C.STY[n]) for n in legend]
    tw = sum(0.16 + 0.06 + 0.075 * len(n) + 0.05 + 0.18 for n in legend) - 0.18
    C.legend_row(s, items, max(0.05, (width - tw) / 2), (legend_h - 0.22) / 2)
    for P, (x0, y0, cw_, ch_) in zip(panels, cells):
        pptx_panel(s, P, x0 + 0.02, y0, cw_ - 0.04, ch_)
    if note:
        C.text(s, 0.06, H - note_h, width - 0.1, note_h - 0.04, note, align="l", valign="t")
    pp = C.pptx_save(p, f"eval_20261201/{name}")
    RESULTS[name] = dict(pdf=C.out_base(f"eval_20261201/{name}") + ".pdf", pptx=pp, min_pt=lo, max_pt=hi, size=(width, H))


def draw_grouped(ax, P):
    cats, series = P["cats"], P["series"]
    n = len(series)
    w = 0.8 / n
    xs = np.arange(len(cats))
    for j, (nm, vals, errs) in enumerate(series):
        fc, ht, ec = C.STY[nm]
        for i, v in enumerate(vals):
            x = i - 0.4 + w * (j + 0.5)
            ax.bar(x, v, width=w * 0.92, color=fc, hatch=ht, edgecolor=ec, lw=0.6)
            e = errs[i] if errs else 0
            if e:
                ax.errorbar(x, v, yerr=e, color=K, capsize=2, lw=0.8)
            if P.get("vlabels") and (P.get("vlabel_series") is None or nm in P["vlabel_series"]):
                ax.text(x, v + (e or 0), " " + P.get("vfmt", "{:.3f}").format(v), rotation=P.get("vrot", 90),
                        ha="center", va="bottom", fontsize=FS)
    if len(cats) == 1 and not cats[0]:
        ax.set_xticks([])
        ax.set_xlim(-0.5, 0.5)
    else:
        ax.set_xticks(xs)
        ax.set_xticklabels(cats)
    ax.set_title(P["title"])
    if P.get("ylim"):
        ax.set_ylim(*P["ylim"])
    if P.get("yticks") is not None:
        ax.set_yticks(P["yticks"])
    if P.get("yfmt"):
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: P["yfmt"].format(v)))
    C.style_ax(ax)


def pptx_panel(s, P, x, y, w, h):
    cats = [c.replace("\n", " ") for c in P["cats"]]
    single = len(cats) == 1 and not cats[0]
    ser = [(nm, vals, errs, C.STY[nm]) for nm, vals, errs in P["series"]]
    yl = P.get("ylim")
    numfmt = {"{:.0f}": "0", "{:.1f}": "0.0", "{:.2f}": "0.00", "{:.3f}": "0.000"}.get(P.get("yfmt") or "{:.2f}", "0.00")
    vfmt = {"{:.0f}": "0", "{:.1f}": "0.0", "{:.2f}": "0.00", "{:.3f}": "0.000"}.get(P.get("vfmt", "{:.3f}"), "0.000")
    ch = C.bar_chart(s, x, y, w, h, [" "] if single else cats, ser, title=P["title"], ylim=yl, numfmt=numfmt,
                     labels=bool(P.get("vlabels")), label_fmt=vfmt, gap=40 if single else 60)
    if P.get("vlabels") and P.get("vlabel_series") is not None:
        for (nm, *_), sr in zip(ser, ch.plots[0].series):
            if nm not in P["vlabel_series"]:
                sr.data_labels.show_value = False
    if P.get("vlabels") and P.get("vrot", 90) == 90:
        for sr in ch.plots[0].series:
            dl = sr._element.find(C.qn("c:dLbls"))
            if dl is not None:
                tx = dl.find(C.qn("c:txPr"))
                if tx is not None:
                    tx.find(C.qn("a:bodyPr")).set("rot", "-5400000")
                    tx.find(C.qn("a:bodyPr")).set("vert", "horz")


def ms(v):
    a = np.asarray(v, float)
    return float(a.mean()), float(a.std(ddof=1)) if len(a) > 1 else 0.0


# ---------------------------------------------------------------- 그림들
def fig_nusc(S):
    models = ["HiP-AD (paper)", "LiDAR token", "Radar token", "Language final"]
    mets = [("mAP", f"Detection mAP {UP}"), ("NDS", f"NDS {UP}"), ("map_mAP", f"Map mAP {UP}"), ("AMOTA", f"AMOTA {UP}"),
            ("L2_avg", f"Plan L2 avg (m) {DN}"), ("col_avg", f"Collision avg (%) {DN}")]
    # 1. 모델 비교
    panels = []
    for m, t in mets:
        ser = []
        for md in models:
            if md == "HiP-AD (paper)":
                ser.append((md, [R.HIPAD[m]], [0]))
            else:
                x = S["nusc"][md][m]
                ser.append((md, [x[0]], [x[1]]))
        top = max(v[0] + (e[0] or 0) for _, v, e in ser)
        panels.append(dict(title=t, cats=[""], series=ser, vlabels=True, vfmt="{:.3f}", ylim=(0, top * 1.55),
                           yfmt="{:.2f}"))
    grid_figure("nusc_models", panels, 3, models, cell_h=1.75,
                note="nuScenes val; 3-seed mean " + r"$\pm$" + " s.d.; HiP-AD = values reported in its paper.")
    # 2. 날씨
    ser3 = ["LiDAR token", "Radar token", "Language final"]
    panels = []
    for m, t in mets:
        ser = [(s_, [S["nusc_weather"][s_][m][w][0] for w in NUSC_WEATHERS],
                [S["nusc_weather"][s_][m][w][1] for w in NUSC_WEATHERS]) for s_ in ser3]
        panels.append(dict(title=t, cats=NUSC_WEATHERS, series=ser, yfmt="{:.2f}"))
    grid_figure("nusc_weather", panels, 3, ser3, cell_h=1.70,
                note="nuScenes val samples: Day 4,449 / Rain 968 / Night 602 (no split in the HiP-AD paper).")
    # 3. 동적/정적(0.5 m/s 기준)
    mets4 = [("mAP", f"mAP {UP}"), ("NDS", f"NDS {UP}"), ("mAVE", f"mAVE (m/s) {DN}"), ("col_avg", f"Collision (%) {DN}")]
    panels = []
    for m, t in mets4:
        ser = [(s_, [S["nusc_motion"][s_][m][g][0] for g in ("dynamic", "static")],
                [S["nusc_motion"][s_][m][g][1] for g in ("dynamic", "static")]) for s_ in ser3]
        panels.append(dict(title=t, cats=["dynamic", "static"], series=ser, yfmt="{:.2f}"))
    grid_figure("nusc_dynamic_static", panels, 4, ser3, cell_h=1.75,
                note=f"nuScenes val; dynamic = GT speed {GE} 0.5 m/s, static otherwise.")


def fig_motion_attr():
    import make_motion_attr_report as MA   # 원 생성기의 getter 정의만 사용(main 미실행)
    labs = [("LiDAR token", "lidar"), ("Radar token", "radar"), ("Language final", "lang_final")]
    GR = ("dynamic", "static")
    T = {}
    for lab, pre in labs:
        t = {}
        for g in GR:
            t[f"amota_{g}"] = MA.get(pre, "motion_attr_track.json", lambda d, g=g: d["groups"][g]["amota"])
            for k, f in (("mAP", lambda r: r["mAP"]), ("NDS", lambda r: r["NDS"]), ("mAVE", lambda r: r["tp_errors"]["vel_err"])):
                t[f"{k}_{g}"] = MA.get(pre, "motion_attr_det.json", lambda d, g=g, f=f: f(d["groups"][g]))
        T[lab] = t
    panels = []
    for key, title in (("amota", f"Tracking AMOTA {UP}"), ("mAP", f"mAP {UP}"), ("NDS", f"NDS {UP}"), ("mAVE", f"mAVE (m/s) {DN}")):
        ser = [(lab, [T[lab][f"{key}_{g}"][0] for g in GR], [T[lab][f"{key}_{g}"][1] for g in GR]) for lab, _ in labs]
        panels.append(dict(title=title, cats=list(GR), series=ser, yfmt="{:.2f}"))
    grid_figure("nusc_motion_attr", panels, 4, [l for l, _ in labs], cell_h=1.75,
                note="nuScenes val; dynamic / static by official nuScenes box attributes (GT-side split).")


def fig_b2d(S):
    B = S["b2d"]
    labs = ["HiP-AD (paper)", "Fold A", "Fold B", "Mean A/B"]
    hip = {"DS": 86.77, "SR": 69.09, "Efficiency": 203.12, "Comfort": 19.36}       # make_report.py 와 같은 문헌값
    panels = []
    for m, t in (("DS", f"Driving score {UP}"), ("SR", f"Success (%) {UP}"), ("Efficiency", f"Efficiency {UP}"),
                 ("Comfort", f"Comfortness {UP}")):
        v = [hip[m], B["folds"]["A"]["overall"][m], B["folds"]["B"]["overall"][m], B["mean_AB"]["overall"][m]]
        ser = [(l_, [x], [0]) for l_, x in zip(labs, v)]
        panels.append(dict(title=t, cats=[""], series=ser, vlabels=True, vfmt="{:.2f}", ylim=(0, max(v) * 1.55),
                           yfmt="{:.0f}"))
    grid_figure("b2d_closedloop_models", panels, 4, labs, cell_h=1.85,
                note="Bench2Drive closed loop, 220 routes. Ours = GRPO final with teacher folds A / B;\nHiP-AD = values reported in its paper.")
    # 날씨
    n = {w: B["folds"]["A"]["weather"][w]["n_routes"] for w in B2D_WEATHERS}
    panels = []
    for m, t, f in (("DS", f"Driving score {UP}", "{:.0f}"), ("SR", f"Success rate (%) {UP}", "{:.0f}"), ("Comfort", f"Comfortness {UP}", "{:.0f}")):
        ser = [(s_, [B["folds"][s_[-1]]["weather"][w][m] for w in B2D_WEATHERS], None) for s_ in ("Fold A", "Fold B")]
        panels.append(dict(title=t, cats=B2D_WEATHERS, series=ser, yfmt=f))
    grid_figure("b2d_weather", panels, 3, ["Fold A", "Fold B"], cell_h=1.80,
                note="Routes: " + ", ".join(f"{w} {n[w]}" for w in B2D_WEATHERS) +
                ".  Night: sun altitude < 0" + r"$^\circ$" + ";\nRain: precipitation " + GE + " 30; "
                "Fog: fog density " + GE + " 50; otherwise Clear.")
    # 충돌
    cats = ["overall"] + B2D_WEATHERS
    panels = []
    for k, t in (("col_dynamic", "Vehicles / pedestrians (count)"), ("col_static", "Layout / static objects (count)")):
        ser = [(s_, [(B["folds"][s_[-1]]["overall"] if c == "overall" else B["folds"][s_[-1]]["weather"][c])[k] for c in cats], None)
               for s_ in ("Fold A", "Fold B")]
        panels.append(dict(title=t, cats=["All"] + B2D_WEATHERS, series=ser, yfmt="{:.0f}"))
    grid_figure("b2d_collisions", panels, 2, ["Fold A", "Fold B"], cell_h=1.85,
                note="Bench2Drive closed loop, 220 routes: collision counts with dynamic agents vs static layout.")
    return B


def fig_ability(B):
    W = C.W_07
    abl = ["Merging", "Overtaking", "Emergency_Brake", "Give_Way", "Traffic_Signs"]
    hipab = {"Merging": 50.00, "Overtaking": 84.44, "Emergency_Brake": 83.33, "Give_Way": 40.00, "Traffic_Signs": 72.10}
    ser = ["HiP-AD (paper)", "Fold A", "Fold B"]
    sty = {"HiP-AD (paper)": (WH, "", K), "Fold A": (G3, "", K), "Fold B": (G1, "", K)}
    leg_h, note_h, row = 0.34, 0.46, 0.58
    H = leg_h + len(abl) * row + 0.50 + note_h
    fig = plt.figure(figsize=(W, H))
    L = 1.30
    ax = fig.add_axes([L / W, (note_h + 0.50) / H, (W - L - 0.12) / W, (len(abl) * row) / H])
    h = 0.8 / 3
    vals = {}
    for j, s_ in enumerate(ser):
        fc, ht, ec = sty[s_]
        for i, a_ in enumerate(abl):
            y = i - 0.4 + h * (j + 0.5)
            if s_ == "HiP-AD (paper)":
                ax.barh(y, hipab[a_], height=h * 0.92, color=fc, edgecolor=ec, lw=0.6)
                vals[(s_, a_)] = (hipab[a_], None)
                continue
            r = B["folds"][s_[-1]]["ability"][a_]
            if a_ == "Traffic_Signs":
                lo, hi = r["lower_bound"], r["upper_bound"]
                ax.barh(y, hi, height=h * 0.92, facecolor=WH, hatch="///", edgecolor=ec, lw=0.6)
                ax.barh(y, lo, height=h * 0.92, color=fc, edgecolor=ec, lw=0.6)
                vals[(s_, a_)] = (lo, hi)
            else:
                ax.barh(y, r["SR"], height=h * 0.92, color=fc, edgecolor=ec, lw=0.6)
                vals[(s_, a_)] = (r["SR"], None)
    ax.set_yticks(range(len(abl)))
    ax.set_yticklabels([a.replace("_", " ") for a in abl])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Ability success rate (%)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color=G4, lw=0.6); ax.set_axisbelow(True)
    hs = [plt.Rectangle((0, 0), 1, 1, fc=sty[s][0], ec=K, lw=0.6) for s in ser] + \
         [plt.Rectangle((0, 0), 1, 1, fc=WH, hatch="///", ec=K, lw=0.6)]
    fig.legend(hs, ser + ["upper bound"], loc="center", bbox_to_anchor=(0.5, 1 - leg_h / 2 / H), ncol=4,
               handlelength=1.1, handleheight=0.9, borderaxespad=0, columnspacing=0.7)
    note = "Traffic Signs: solid = lower bound, hatched = upper\nbound (the exact value needs the CARLA map)."
    fig.text(0.06 / W, (note_h - 0.02) / H, note, ha="left", va="top")
    lo, hi = C.save(fig, "eval_20261201/b2d_ability", W)
    plt.close(fig)
    # pptx: 가로 막대(군집) + Traffic Signs 상한은 별도 계열(빗금)로 겹쳐 둔다
    p, s = C.new_pres(W, H)
    C.legend_row(s, [(n, sty[n]) for n in ser] + [("upper bound", (WH, "///", K))], 0.3, 0.04, maxw=W - 0.4)
    cats = [a.replace("_", " ") for a in abl]
    series = [(s_, [vals[(s_, a)][0] for a in abl], None, sty[s_]) for s_ in ser]
    ch = C.bar_chart(s, 0.05, leg_h, W - 0.1, len(abl) * row + 0.50, cats, series, ylim=(0, 100), numfmt="0",
                     horizontal=True, gap=40)
    ch.value_axis.has_title = True
    ch.value_axis.axis_title.text_frame.text = "Ability success rate (%)"
    for pgh in ch.value_axis.axis_title.text_frame.paragraphs:
        for r_ in pgh.runs:
            C._font(r_.font)
    C.text(s, 0.06, H - note_h, W - 0.1, note_h - 0.02, note
           + f"\nUpper bounds: Fold A {vals[('Fold A','Traffic_Signs')][1]:.2f}, Fold B {vals[('Fold B','Traffic_Signs')][1]:.2f} "
           "(bars show lower bounds).", align="l", valign="t")
    pp = C.pptx_save(p, "eval_20261201/b2d_ability")
    RESULTS["b2d_ability"] = dict(pdf=C.out_base("eval_20261201/b2d_ability") + ".pdf", pptx=pp, min_pt=lo, max_pt=hi, size=(W, H))


def fig_navsim():
    Rr = "/home1/irteam/data-vol1/src/HiP-AD"
    CJ = json.load(open(f"{Rr}/results/navsim_epdms91_20261130/apply/compare.json"))["navtest"]
    N = json.load(open(f"{Rr}/results/eval_breakdown_20261201/navsim/nc_split_agswitch.json"))
    Kk = [("NC", "no_at_fault_collisions"), ("DAC", "drivable_area_compliance"), ("DDC", "driving_direction_compliance"),
          ("TLC", "traffic_light_compliance"), ("EP", "ego_progress"), ("TTC", "time_to_collision_within_bound"),
          ("LK", "lane_keeping"), ("HC", "history_comfort"), ("EC", "two_frame_extended_comfort"), ("EPDMS", "score")]
    sub = {}
    for v in ("old", "new"):
        sub[v] = [ms([CJ[f"s{s}"][v][k] for s in range(3)]) for _, k in Kk]
    nc = {}
    for tag in ("switch", "agswitch"):
        a = np.array([[N[tag][str(s)]["navtest"][k] for k in ("NC0", "NC05")] for s in range(3)], float)
        nc[tag] = (a.mean(0), a.std(0, ddof=1))
    lab_old, lab_new = "before fix (90.60)", "final (91.08)"
    C.STY[lab_old] = C.STY["before fix"]; C.STY[lab_new] = C.STY["final"]
    W = C.W_FULL
    leg_h, c1, c2 = 0.30, 2.05, 1.95
    H = leg_h + c1 + c2 + 0.04
    fig = plt.figure(figsize=(W, H))
    # (a) 하위 점수
    ax = fig.add_axes([0.46 / W, 1 - (leg_h + c1 - 0.30) / H, (W - 0.52) / W, (c1 - 0.30 - 0.24) / H])
    x = np.arange(len(Kk)); w = 0.38
    for off, v, lab in ((-w / 2, "old", lab_old), (w / 2, "new", lab_new)):
        fc, ht, ec = C.STY[lab]
        m = [a for a, _ in sub[v]]; e = [b for _, b in sub[v]]
        ax.bar(x + off, m, w, yerr=e, color=fc, edgecolor=ec, lw=0.6, capsize=2, error_kw=dict(lw=0.8))
        if v == "new":
            for xi, mi, ei in zip(x, m, e):
                ax.text(xi + off, mi + ei, " " + f"{mi:.2f}", ha="center", va="bottom", rotation=90)
    ax.set_xticks(x); ax.set_xticklabels([k for k, _ in Kk]); ax.set_ylim(80, 108)
    ax.set_title("navtest (3 seeds): sub-scores and EPDMS"); C.style_ax(ax)
    # (b) NC 실패
    bw = 3.0
    ax2 = fig.add_axes([0.46 / W, 1 - (leg_h + c1 + c2 - 0.50) / H, (bw - 0.52) / W, (c2 - 0.50 - 0.24) / H])
    xs = np.arange(2)
    for off, tag, lab in ((-w / 2, "switch", lab_old), (w / 2, "agswitch", lab_new)):
        fc, ht, ec = C.STY[lab]
        mm, ee = nc[tag]
        ax2.bar(xs + off, mm, w, yerr=ee, color=fc, edgecolor=ec, lw=0.6, capsize=2, error_kw=dict(lw=0.8))
        for xi, mi, ei in zip(xs, mm, ee):
            ax2.text(xi + off, mi + ei + 2, f"{mi:.1f}", ha="center", va="bottom")
    ax2.set_xticks(xs); ax2.set_xticklabels(["agent\n(NC = 0)", "static only\n(NC = 0.5)"])
    ax2.set_ylim(0, max(nc["switch"][0] + nc["switch"][1]) * 1.3)
    ax2.set_title("navtest NC failures (tokens)"); C.style_ax(ax2)
    hs = [plt.Rectangle((0, 0), 1, 1, fc=C.STY[l][0], ec=K, lw=0.6) for l in (lab_old, lab_new)]
    fig.legend(hs, [lab_old, lab_new], loc="center", bbox_to_anchor=(0.5, 1 - leg_h / 2 / H), ncol=2,
               handlelength=1.1, handleheight=0.9, borderaxespad=0)
    note = ("Final: navtest 91.08 / navhard 36.03.\nBefore the agent-geometry\nswitch: 90.60 / 35.35.\n"
            "Weather is not in the metadata;\nall navtest tokens are daytime.")
    fig.text((bw + 0.25) / W, 1 - (leg_h + c1 + 0.25) / H, note, ha="left", va="top")
    lo, hi = C.save(fig, "eval_20261201/navsim_final_agswitch", W)
    plt.close(fig)
    p, s = C.new_pres(W, H)
    C.legend_row(s, [(lab_old, C.STY[lab_old]), (lab_new, C.STY[lab_new])], 1.6, (leg_h - 0.22) / 2)
    pptx_panel(s, dict(title="navtest (3 seeds): sub-scores and EPDMS", cats=[k for k, _ in Kk],
                       series=[(lab_old, [a for a, _ in sub["old"]], [b for _, b in sub["old"]]),
                               (lab_new, [a for a, _ in sub["new"]], [b for _, b in sub["new"]])],
                       ylim=(80, 108), yfmt="{:.0f}", vlabels=True, vfmt="{:.2f}", vlabel_series=[lab_new]),
               0.02, leg_h, W - 0.04, c1)
    pptx_panel(s, dict(title="navtest NC failures (tokens)", cats=["agent (NC = 0)", "static only (NC = 0.5)"],
                       series=[(lab_old, list(nc["switch"][0]), list(nc["switch"][1])),
                               (lab_new, list(nc["agswitch"][0]), list(nc["agswitch"][1]))],
                       ylim=(0, float(max(nc["switch"][0] + nc["switch"][1]) * 1.3)), yfmt="{:.0f}", vlabels=True,
                       vfmt="{:.1f}", vrot=0),
               0.02, leg_h + c1, bw, c2)
    C.text(s, bw + 0.25, leg_h + c1 + 0.25, W - bw - 0.3, 1.2, note, align="l", valign="t")
    pp = C.pptx_save(p, "eval_20261201/navsim_final_agswitch")
    RESULTS["navsim_final_agswitch"] = dict(pdf=C.out_base("eval_20261201/navsim_final_agswitch") + ".pdf", pptx=pp,
                                            min_pt=lo, max_pt=hi, size=(W, H))


def main():
    S = R.collect()
    fig_nusc(S)
    fig_motion_attr()
    B = fig_b2d(S)
    fig_ability(B)
    fig_navsim()
    json.dump(RESULTS, open(os.path.join(HERE, "eval_figs_report.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
