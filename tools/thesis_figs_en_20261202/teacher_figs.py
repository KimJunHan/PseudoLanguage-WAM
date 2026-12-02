# 수정(2026-12-02): 영문·세리프·무채색 + pptx (사용자 지시)
#   학위논문 교사 기하 그림 3 종(figures/teacher_geometry_20261201/{sum_by_condition,frame_day_near,frame_fail_speed_error})
#   을 같은 데이터로 다시 그린다. 원 생성기 tools/teacher_geometry_sensors/figures.py 는 고치지 않고 함수만 import 한다.
#   데이터(읽기 전용): results/teacher_geometry_sensors_20261201/{metrics.json, gt_table.pkl, teacher_table.pkl, model_preds/*_s0.pkl},
#     표본 토큰 = docs/figures/teacher_geometry_20261201/frames_selected.json (원 그림과 같은 표본), 카메라·LiDAR·레이더 원자료.
#   글자는 모두 Latin Modern Roman 11 pt(인쇄 크기). 카메라 위 물체별 긴 글자(GT/T 거리·속력)는 번호 꼬리표로 바꾸고
#   같은 값은 아래 표(r_GT, |v*|, r_T, |v_T|)에 둔다(값 동일).
#   실행: source /home1/irteam/data-vol1/hipad_env.sh; .../envs/hipad_bw/bin/python tools/thesis_figs_en_20261202/teacher_figs.py
import json
import math
import os
import pickle
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "teacher_geometry_sensors"))
import figures as F  # noqa: E402  (원 생성기: 투영·상자·표본 함수만 사용)
import tg_common as T  # noqa: E402
sys.path.insert(0, HERE)
import figstyle as C  # noqa: E402  (rcParams 를 다시 덮어쓴다)
from figstyle import plt, FS, K, G1, G2, G3, G4, WH, ACC, GE  # noqa: E402
from matplotlib import patheffects as pe  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402
from PIL import Image  # noqa: E402

plt.rcParams.update({"axes.grid": False, "savefig.dpi": 200})
RESULTS = {}
MODELS = ["lang", "lidar_tok", "radar_tok"]
ENT_STY = {"teacher": (WH, "", K), "lang": (ACC, "", K), "lidar_tok": (G3, "", K), "radar_tok": (G2, "///", K)}
ENT_LBL = {"teacher": "Teacher (Qwen2-VL-2B, camera only)", "lang": "Language (final)", "lidar_tok": "LiDAR-token model",
           "radar_tok": "Radar-token model"}
MK = {"lang": ("o", ACC, 1.4), "lidar_tok": ("^", G1, 1.0), "radar_tok": ("D", G2, 1.0)}
HALO_W = 0.9   # 선 굵기 + 흰 테두리(밤 사진에서도 보이게)


# ================================================================ 조건별 요약
def sum_by_condition(M):
    W = C.W_FULL
    conds = ["day", "rain", "night"]
    ents = ["teacher"] + MODELS
    leg_h, cell_h, note_h = 0.52, 2.0, 0.46
    H = leg_h + cell_h + note_h
    fig = plt.figure(figsize=(W, H))
    cw = W / 3
    left, bot, top_t = 0.46, 0.28, 0.24
    panels = []
    for pi, (title, fn, ylim) in enumerate((
            ("Depth error |r " + "−" + " r_GT| (m)",
             lambda c, e: M["dist"]["by_cond"][c]["T_vs_GT_abs" if e == "teacher" else f"{e}_vs_GT_abs"], None),
            ("Velocity error AVE (m/s)", lambda c, e: M["vel"]["by_cond"][c][f"{e}_ave"], None),
            ("Dyn./static balanced acc.", lambda c, e: {"mean": M["dyn"]["by_cond"][c][e]["balanced_acc"]}, (0.5, 1.0)))):
        ax = fig.add_axes([(pi * cw + left) / W, (note_h + bot) / H, (cw - left - 0.08) / W, (cell_h - bot - top_t) / H])
        w = 0.8 / len(ents)
        ser = []
        for j, e in enumerate(ents):
            fc, ht, ec = ENT_STY[e]
            vals, plus, minus = [], [], []
            for i, c in enumerate(conds):
                d = fn(c, e)
                x = i - 0.4 + w * (j + 0.5)
                ax.bar(x, d["mean"], width=w * 0.92, color=fc, hatch=ht, edgecolor=ec, lw=0.6)
                vals.append(d["mean"])
                if "lo" in d:
                    ax.errorbar(x, d["mean"], yerr=[[d["mean"] - d["lo"]], [d["hi"] - d["mean"]]], color=K, lw=0.8, capsize=2)
                    plus.append(d["hi"] - d["mean"]); minus.append(d["mean"] - d["lo"])
            ser.append((e, vals, plus or None, minus or None))
        ax.set_xticks(range(3)); ax.set_xticklabels(conds)
        ax.set_title(title.replace("|r − r_GT|", r"$|r - r_\mathrm{GT}|$"))
        if ylim:
            ax.set_ylim(*ylim)
        C.style_ax(ax)
        panels.append((title, ser, ylim, pi))
    hs = [plt.Rectangle((0, 0), 1, 1, fc=ENT_STY[e][0], hatch=ENT_STY[e][1], ec=K, lw=0.6) for e in ents]
    fig.legend(hs, [ENT_LBL[e] for e in ents], loc="center", bbox_to_anchor=(0.5, 1 - leg_h / 2 / H), ncol=2,
               handlelength=1.1, handleheight=0.9, borderaxespad=0)
    n = {c: M["vel"]["by_cond"][c]["n"] for c in conds}
    note = (f"Common object set: day {n['day']:,}, rain {n['rain']:,}, night {n['night']:,}. Whiskers: 95% scene-bootstrap CI.\n"
            "night includes night rain; rain = daytime rain (scene description). Models: 3-seed mean.")
    fig.text(0.06 / W, (note_h - 0.04) / H, note, ha="left", va="top")
    lo, hi = C.save(fig, "teacher_geometry_20261201/sum_by_condition", W)
    plt.close(fig)
    # pptx
    p, s = C.new_pres(W, H)
    C.legend_row(s, [(ENT_LBL[e], ENT_STY[e]) for e in ents], 0.35, 0.03, maxw=W - 0.6)
    for title, ser, ylim, pi in panels:
        series = [(ENT_LBL[e], v, None, ENT_STY[e]) for e, v, _, _ in ser]
        ch = C.bar_chart(s, pi * cw + 0.02, leg_h, cw - 0.04, cell_h, conds, series, title=title, ylim=ylim, numfmt="0.0")
        for (e, v, pl, mi), sr in zip(ser, ch.plots[0].series):
            if pl:
                C.add_errbars(sr, pl, mi)
    C.text(s, 0.06, H - note_h, W - 0.1, note_h - 0.04, note, align="l", valign="t")
    pp = C.pptx_save(p, "teacher_geometry_20261201/sum_by_condition")
    RESULTS["sum_by_condition"] = dict(pdf=C.out_base("teacher_geometry_20261201/sum_by_condition") + ".pdf", pptx=pp,
                                       min_pt=lo, max_pt=hi, size=(W, H))


# ================================================================ 대표 장면
def clip_seg(p0, p1, W=1600, H=900):
    """Liang-Barsky: 선분을 [0,W]x[0,H] 로 자른다. 밖이면 None."""
    x0, y0 = p0; dx, dy = p1[0] - x0, p1[1] - y0
    t0, t1 = 0.0, 1.0
    for pp_, q in ((-dx, x0), (dx, W - x0), (-dy, y0), (dy, H - y0)):
        if pp_ == 0:
            if q < 0:
                return None
            continue
        t = q / pp_
        if pp_ < 0:
            t0 = max(t0, t)
        else:
            t1 = min(t1, t)
        if t0 > t1:
            return None
    return (x0 + t0 * dx, y0 + t0 * dy), (x0 + t1 * dx, y0 + t1 * dy)


def box_segments(info, cam, corners):
    uv, z = F.project(info, cam, corners)
    if (z < 0.5).any():
        return None, None
    if uv[:, 0].max() < 0 or uv[:, 0].min() > 1600 or uv[:, 1].max() < 0 or uv[:, 1].min() > 900:
        return None, None
    segs = []
    for a, b in F.EDGES:
        c = clip_seg(uv[a], uv[b])
        if c:
            segs.append(c)
    return uv, segs


def frame_figure(sel, info, gt, tt, preds, radar_pts, cond):
    tok = sel["token"]
    g = gt[gt.token == tok]
    zg = -float(info["lidar2ego_translation"][2])
    tm = g[g.t_idx >= 0].sort_values("r_gt")
    idx_of = {k: i + 1 for i, k in enumerate(tm.index)}           # 표 순서 = 꼬리표 번호
    tun = tt[(tt.token == tok) & (~tt.matched2)]
    W = C.W_FULL
    title_h, camt_h = 0.26, 0.22
    cam_w = (W - 0.08) / 3; cam_h = cam_w * 9 / 16
    bev_h = 3.05
    nrow = max(len(tm), 1)
    tab_h = 0.23 * (nrow + 1) + 0.06
    note_h = 1.04
    H = title_h + camt_h + cam_h + 0.10 + bev_h + 0.12 + tab_h + note_h
    fig = plt.figure(figsize=(W, H))
    y = title_h
    rec = dict(cams=[], segs=[], tags=[], W=W, H=H)
    cams = [("CAM_FRONT_LEFT", "Front left"), ("CAM_FRONT", "Front"), ("CAM_FRONT_RIGHT", "Front right")]
    for ci, (cam, cname) in enumerate(cams):
        x0 = ci * (cam_w + 0.04)
        ax = fig.add_axes([x0 / W, 1 - (y + camt_h + cam_h) / H, cam_w / W, cam_h / H])
        img_path = os.path.join(T.ROOT, info["cams"][cam]["data_path"])
        ax.imshow(Image.open(img_path))
        ax.set_xlim(0, 1600); ax.set_ylim(900, 0); ax.axis("off"); ax.set_title(cname)
        rec["cams"].append(dict(path=img_path, x=x0, y=y + camt_h, w=cam_w, h=cam_h, title=cname))
        placed = []

        def put_tag(u, v, n):
            for (pu, pv) in placed:                                    # 겹치면 위로 민다
                if abs(pu - u) < 75 and abs(pv - v) < 90:
                    v = pv - 95
            v = min(max(v, 60), 870); u = min(max(u, 50), 1550)
            placed.append((u, v))
            ax.text(u, v, str(n), ha="center", va="center", fontsize=FS, color=K, clip_on=True,
                    bbox=dict(fc=WH, ec=K, lw=0.5, boxstyle="square,pad=0.12"))
            rec["tags"].append((ci, u, v, str(n)))

        def draw(segs, color, ls, lw):
            for (a, b) in segs:
                ax.plot([a[0], b[0]], [a[1], b[1]], color=color, ls=ls, lw=lw, solid_capstyle="butt",
                        path_effects=[pe.Stroke(linewidth=lw + HALO_W, foreground=WH, alpha=0.8), pe.Normal()])
            rec["segs"].append((ci, segs, color, ls, lw))

        for ix, r in g.iterrows():
            uv, segs = box_segments(info, cam, T.box_corners(np.array([r.x, r.y, r.z, r.l, r.w, r.h, r.yaw])))
            if uv is None:
                continue
            draw(segs, K, "-", 0.7)
        for ix, r in tm.iterrows():
            o = dict(name=r["name"], t_x=r.t_x, t_y=r.t_y, t_l=r.t_l, t_w=r.t_w, t_heading=r.t_heading)
            uv, segs = box_segments(info, cam, T.box_corners(F.teacher_box(o, zg)))
            if uv is not None:
                draw(segs, G1, (0, (3, 2)), 1.0)
                if r.t_motion == "moving" and np.isfinite(r.t_dx1):
                    a = np.array([[r.t_x, r.t_y, zg], [r.t_x + r.t_dx1, r.t_y + r.t_dy1, zg]])
                    uva, za = F.project(info, cam, a)
                    if (za > 0.5).all():
                        ax.annotate("", xy=uva[1], xytext=uva[0], arrowprops=dict(arrowstyle="->", color=G1, lw=1.4))
            # 번호 꼬리표: GT 상자 윗면 중앙(카메라에 보일 때)
            uvg, _ = box_segments(info, cam, T.box_corners(np.array([r.x, r.y, r.z, r.l, r.w, r.h, r.yaw])))
            if uvg is not None:
                u0 = uvg[4:, 0].mean(); v0 = uvg[4:, 1].min() - 45
                if -50 <= u0 <= 1650:
                    put_tag(u0, v0, idx_of[ix])
        for _, r in tun.iterrows():
            o = dict(name=r["name"], t_x=r.x, t_y=r.y, t_l=1.0, t_w=1.0, t_heading=None)
            uv, segs = box_segments(info, cam, T.box_corners(F.teacher_box(o, zg)))
            if uv is not None:
                draw(segs, G1, (0, (1, 1.5)), 1.0)
    y += camt_h + cam_h + 0.10
    # ---- BEV
    bev_w = bev_h - 0.30
    axb = fig.add_axes([0.62 / W, 1 - (y + bev_h - 0.36) / H, bev_w / W, (bev_h - 0.36) / H])
    pts = np.fromfile(os.path.join(T.ROOT, info["lidar_path"]), dtype=np.float32).reshape(-1, 5)
    keep = (pts[:, 2] > zg + 0.25) & (pts[:, 2] < zg + 3.0)
    axb.scatter(pts[keep, 0], pts[keep, 1], s=0.3, c=G3, lw=0, rasterized=True)
    rp, rv, _ = radar_pts
    if len(rp):
        axb.scatter(rp[:, 0], rp[:, 1], s=6, c=G2, marker="s", lw=0)
        mv = np.linalg.norm(rv, axis=1) > 0.3
        axb.quiver(rp[mv, 0], rp[mv, 1], rv[mv, 0], rv[mv, 1], color=G2, angles="xy", scale_units="xy", scale=1, width=0.004)
    for _, r in g.iterrows():
        cn = T.box_corners(np.array([r.x, r.y, r.z, r.l, r.w, r.h, r.yaw]))[:4, :2]
        axb.add_patch(Polygon(cn, closed=True, fill=False, ec=K, lw=0.8))
        if np.isfinite(r.vx) and math.hypot(r.vx, r.vy) >= T.MOVE_TH:
            axb.annotate("", xy=(r.x + r.vx, r.y + r.vy), xytext=(r.x, r.y), arrowprops=dict(arrowstyle="->", color=K, lw=0.8))
    for _, r in tm.iterrows():
        o = dict(name=r["name"], t_x=r.t_x, t_y=r.t_y, t_l=r.t_l, t_w=r.t_w, t_heading=r.t_heading)
        cn = T.box_corners(F.teacher_box(o, zg))[:4, :2]
        axb.add_patch(Polygon(cn, closed=True, fill=False, ec=G1, lw=1.0, ls=(0, (3, 2))))
        if np.isfinite(r.t_dx3):
            fx = [r.t_x] + [r.t_x + r[f"t_dx{k}"] for k in (1, 2, 3)]; fy = [r.t_y] + [r.t_y + r[f"t_dy{k}"] for k in (1, 2, 3)]
            axb.plot(fx, fy, color=G1, lw=1.0, ls=(0, (3, 2)), marker="o", ms=2.5)
    tsl = tt[tt.token == tok]
    axb.scatter(tsl[~tsl.matched2].x, tsl[~tsl.matched2].y, marker="x", s=28, c=G1, lw=1.2)
    Rm, tm_ = T.lidar2global(info)
    for m in MODELS:
        pr = preds[m].get(tok)
        if pr is None or len(pr["score"]) == 0:
            continue
        pl = (pr["xyz"] - tm_) @ Rm
        vl = np.concatenate([pr["vel"], np.zeros((len(pl), 1))], 1) @ Rm
        mk, col, lw = MK[m]
        axb.scatter(pl[:, 0], pl[:, 1], s=14, marker=mk, facecolors="none", edgecolors=col, lw=lw)
        mvv = np.linalg.norm(vl[:, :2], axis=1) >= T.MOVE_TH
        axb.quiver(pl[mvv, 0], pl[mvv, 1], vl[mvv, 0], vl[mvv, 1], color=col, angles="xy", scale_units="xy", scale=1, width=0.003)
    axb.add_patch(Polygon(np.array([[-0.9, -1.0], [0.9, -1.0], [0.9, 3.0], [-0.9, 3.0]]), closed=True, fc=G1, ec="none"))
    for rad in (10, 20, 30, 50):
        axb.add_patch(plt.Circle((0, 0), rad, fill=False, ls=":", ec=G3, lw=0.6))
    axb.set_xlim(-42, 42); axb.set_ylim(-28, 56); axb.set_aspect("equal", adjustable="box")
    axb.set_xticks([-40, -20, 0, 20, 40]); axb.set_yticks([-20, 0, 20, 40])
    axb.set_xlabel("x right (m), LiDAR frame"); axb.set_ylabel("y forward (m)", labelpad=1)
    axb.spines[["top", "right"]].set_visible(True)
    hd = [Line2D([], [], ls="", marker="o", ms=3, mfc=G3, mec=G3),
          Line2D([], [], ls="", marker="s", ms=4, mfc=G2, mec=G2),
          Line2D([], [], color=K, lw=0.8),
          Line2D([], [], color=G1, lw=1.0, ls=(0, (3, 2)), marker="o", ms=2.5),
          Line2D([], [], ls="", marker="x", ms=5, mec=G1, mew=1.2),
          Line2D([], [], ls="", marker="o", ms=5, mfc="none", mec=ACC, mew=1.4),
          Line2D([], [], ls="", marker="^", ms=5, mfc="none", mec=G1, mew=1.0),
          Line2D([], [], ls="", marker="D", ms=4.5, mfc="none", mec=G2, mew=1.0)]
    lb = ["LiDAR points (above ground)", "Radar points + Doppler (1 s)", "GT box + velocity (1 s)",
          "Teacher box + 1/2/3 s future", "Teacher slot, unmatched (2 m)", "Language (final)", "LiDAR-token model",
          "Radar-token model"]
    lx = (0.62 + bev_w + 0.22) / W
    leg = fig.legend(hd, lb, loc="upper left", bbox_to_anchor=(lx, 1 - (y + 0.05) / H), ncol=1, borderaxespad=0,
                     handlelength=1.8, labelspacing=0.35, title="Models: seed 0, score " + GE + " 0.3", title_fontsize=FS)
    leg._legend_box.align = "left"
    rec["bev"] = axb; rec["legend"] = leg; rec["legend_items"] = lb
    y += bev_h + 0.12
    # ---- 표
    hdr = ["#", "class", r"$r_\mathrm{GT}$", r"$r_{L,\min}$", r"$r_T$", r"$|v^*|$", r"$v_r^*$", r"$v_r$ radar", r"$|v_T|$",
           "Lang.", "LiDAR", "Radar"]
    hdr_txt = ["#", "class", "r_GT", "r_L,min", "r_T", "|v*|", "v_r*", "v_r radar", "|v_T|", "Lang.", "LiDAR", "Radar"]
    rows = []
    for ix, r in tm.iterrows():
        vr_gt = (r.vx * r.radar_ux + r.vy * r.radar_uy) if r.n_radar > 0 else np.nan
        f = lambda v: "–" if not np.isfinite(v) else f"{v:.1f}"  # noqa: E731
        mvf = lambda m: f(math.hypot(r[f"{m}_s0_vx"], r[f"{m}_s0_vy"])) if r[f"{m}_s0_ok"] else "miss"  # noqa: E731
        rows.append([str(idx_of[ix]), F.SHORT[r["name"]], f(r.r_gt), f(r.r_lidar_min), f(math.hypot(r.t_x, r.t_y)),
                     f(math.hypot(r.vx, r.vy)), f(vr_gt), f(r.radar_vr), f(r.t_speed)] + [mvf(m) for m in MODELS])
    colw = [0.28, 0.64, 0.50, 0.55, 0.45, 0.50, 0.50, 0.66, 0.50, 0.52, 0.54, 0.54]
    tw = sum(colw)
    axt = fig.add_axes([(W - tw) / 2 / W, 1 - (y + tab_h) / H, tw / W, (tab_h - 0.06) / H]); axt.axis("off")
    tb = axt.table(cellText=rows or [["–"] * len(hdr)], colLabels=hdr, colWidths=[c / tw for c in colw],
                   loc="upper center", cellLoc="center", bbox=[0, 0, 1, 1])
    tb.auto_set_font_size(False); tb.set_fontsize(FS)
    for (ri, cj), cell in tb.get_celld().items():
        cell.set_linewidth(0.5); cell.set_edgecolor(K)
        if ri == 0:
            cell.set_facecolor(G4)
    rec["table"] = (hdr_txt, rows, colw, (W - tw) / 2, y, tab_h - 0.06)
    y += tab_h
    n_slots = len(tsl)
    note = (f"Teacher-matched objects (2 m, class-aware): {len(tm)} of {n_slots} slots; image tags = row # (if visible).\n"
            "Distances in m, speeds in m/s; $v_r$ = radial velocity (GT / radar); $r_{L,\\min}$ = nearest\n"
            "LiDAR return in the GT box; last 3 columns = $|v|$ of the models (seed 0). Images: GT box\n"
            "solid, teacher box dashed, unmatched teacher slot dotted.\n"
            "Teacher box height is assumed per class (the teacher outputs BEV only).")
    note_plain = note.replace("$v_r$", "v_r").replace("$r_{L,\\min}$", "r_L,min").replace("$|v|$", "|v|")
    fig.text(0.04 / W, 1 - (y + 0.02) / H, note, ha="left", va="top")
    rec["note"] = note_plain
    ttl = f"{sel['kind']}: sample {tok[:8]} (scene {info['scene_token'][:6]}, {cond})"
    fig.text(0.5, 1 - 0.13 / H, ttl, ha="center", va="center")
    rec["title"] = ttl
    name = f"teacher_geometry_20261201/frame_{sel['kind']}"
    lo, hi = C.save(fig, name, W)
    frame_pptx(fig, rec, name)
    plt.close(fig)
    RESULTS[f"frame_{sel['kind']}"] = dict(pdf=C.out_base(name) + ".pdf", pptx=C.out_base(name) + ".pptx", min_pt=lo,
                                           max_pt=hi, size=(W, H))


def frame_pptx(fig, rec, name):
    from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
    from pptx.enum.dml import MSO_LINE_DASH_STYLE
    from pptx.util import Inches, Pt
    W, H = rec["W"], rec["H"]
    p, s = C.new_pres(W, H)
    C.text(s, 0, 0.02, W, 0.24, rec["title"])
    # 카메라: 원 사진 + 상자 선(연결선) + 번호 꼬리표
    for ci, cm in enumerate(rec["cams"]):
        s.shapes.add_picture(cm["path"], Inches(cm["x"]), Inches(cm["y"]), Inches(cm["w"]), Inches(cm["h"]))
        C.text(s, cm["x"], cm["y"] - 0.21, cm["w"], 0.2, cm["title"])
    for ci, segs, color, ls, lw in rec["segs"]:
        cm = rec["cams"][ci]
        sx, sy = cm["w"] / 1600, cm["h"] / 900
        for (a, b) in segs:
            ln = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(cm["x"] + a[0] * sx), Inches(cm["y"] + a[1] * sy),
                                        Inches(cm["x"] + b[0] * sx), Inches(cm["y"] + b[1] * sy))
            ln.line.color.rgb = C.rgb(color)
            ln.line.width = Pt(lw)
            if ls != "-":
                ln.line.dash_style = MSO_LINE_DASH_STYLE.DASH if ls[1][0] >= 3 else MSO_LINE_DASH_STYLE.ROUND_DOT
    for ci, u, v, n in rec["tags"]:
        cm = rec["cams"][ci]
        x = cm["x"] + u * cm["w"] / 1600; yy = cm["y"] + v * cm["h"] / 900
        tb = C.text(s, x - 0.075, yy - 0.09, 0.15, 0.18, n)
        tb.fill.solid(); tb.fill.fore_color.rgb = C.rgb(WH)
        tb.line.color.rgb = C.rgb(K); tb.line.width = Pt(0.5)
    # BEV: 글자를 모두 숨긴 그림을 축 영역만 잘라 그림으로, 눈금·축 이름은 글상자로
    axb, leg = rec["bev"], rec["legend"]
    hidden = []
    for t in fig.findobj(lambda a: hasattr(a, "get_text")):
        if t.get_visible():
            hidden.append(t); t.set_visible(False)
    others = [a for a in fig.axes if a is not axb]
    for a in others:
        a.set_visible(False)
    leg.set_visible(False)
    fig.canvas.draw()
    dpi = 300
    tmp = os.path.join(HERE, "_bev_tmp.png")
    bb = axb.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.dpi_scale_trans.inverted())
    fig.savefig(tmp, dpi=dpi, bbox_inches=bb)
    s.shapes.add_picture(tmp, Inches(bb.x0), Inches(H - bb.y1), Inches(bb.width), Inches(bb.height))
    os.remove(tmp)
    for t in hidden:
        t.set_visible(True)
    for a in others:
        a.set_visible(True)
    leg.set_visible(True)
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = fig.dpi_scale_trans.inverted()
    for t in axb.get_xticklabels() + axb.get_yticklabels() + [axb.xaxis.label, axb.yaxis.label]:
        if not t.get_visible() or not t.get_text().strip():
            continue
        e = t.get_window_extent(r).transformed(inv)
        rot = -t.get_rotation() if t.get_rotation() else 0
        if rot:
            cx, cy = (e.x0 + e.x1) / 2, H - (e.y0 + e.y1) / 2
            C.text(s, cx - e.height / 2 - 0.05, cy - e.width / 2, e.height + 0.1, e.width, t.get_text(), rot=rot)
        else:
            C.text(s, e.x0 - 0.05, H - e.y1, e.width + 0.1, e.height, t.get_text())
    # 범례: 견본 도형 + 글상자
    le = leg.get_window_extent(r).transformed(inv)
    x0, y0 = le.x0, H - le.y1
    C.text(s, x0, y0, 2.9, 0.2, leg.get_title().get_text(), align="l")
    sw = [("dot", G3), ("sq", G2), ("line", K), ("dash", G1), ("x", G1), ("o", ACC), ("tri", G1), ("dia", G2)]
    for i, ((kind, col), lab) in enumerate(zip(sw, rec["legend_items"])):
        yy = y0 + 0.25 + i * 0.235
        cx = x0 + 0.15
        if kind in ("line", "dash"):
            ln = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(cx - 0.12), Inches(yy + 0.1), Inches(cx + 0.12), Inches(yy + 0.1))
            ln.line.color.rgb = C.rgb(col); ln.line.width = Pt(1)
            if kind == "dash":
                ln.line.dash_style = MSO_LINE_DASH_STYLE.DASH
        elif kind == "x":
            C.text(s, cx - 0.08, yy, 0.16, 0.2, "×", color=col)
        else:
            shp = {"dot": MSO_SHAPE.OVAL, "sq": MSO_SHAPE.RECTANGLE, "o": MSO_SHAPE.OVAL, "tri": MSO_SHAPE.ISOSCELES_TRIANGLE,
                   "dia": MSO_SHAPE.DIAMOND}[kind]
            d = 0.07 if kind in ("dot", "sq") else 0.09
            sh = s.shapes.add_shape(shp, Inches(cx - d / 2), Inches(yy + 0.1 - d / 2), Inches(d), Inches(d))
            if kind in ("dot", "sq"):
                sh.fill.solid(); sh.fill.fore_color.rgb = C.rgb(col)
            else:
                sh.fill.background()
            sh.line.color.rgb = C.rgb(col); sh.line.width = Pt(1.2)
            sh.shadow.inherit = False
        C.text(s, cx + 0.22, yy, 2.6, 0.2, lab, align="l")
    # 표(편집 가능한 pptx 표)
    hdr, rows, colw, tx, ty, th = rec["table"]
    rows = rows or [["–"] * len(hdr)]
    gt_ = s.shapes.add_table(len(rows) + 1, len(hdr), Inches(tx), Inches(ty), Inches(sum(colw)), Inches(th))
    tbl = gt_.table
    for j, cw_ in enumerate(colw):
        tbl.columns[j].width = Inches(cw_)
    for i in range(len(rows) + 1):
        tbl.rows[i].height = Inches(th / (len(rows) + 1))
        for j in range(len(hdr)):
            cell = tbl.cell(i, j)
            cell.text = hdr[j] if i == 0 else rows[i - 1][j]
            cell.margin_left = cell.margin_right = cell.margin_top = cell.margin_bottom = 0
            cell.fill.solid(); cell.fill.fore_color.rgb = C.rgb(G4 if i == 0 else WH)
            for para in cell.text_frame.paragraphs:
                para.alignment = C.PP_ALIGN.CENTER
                for run in para.runs:
                    C._font(run.font)
    # 표 스타일 대신 얇은 검정 테두리
    tblPr = tbl._tbl.tblPr
    tblPr.set("firstRow", "0"); tblPr.set("bandRow", "0")
    C.text(s, 0.04, ty + th + 0.08, W - 0.08, 1.0, rec["note"], align="l", valign="t")
    C.pptx_save(p, name)


def main():
    M = json.load(open(os.path.join(T.OUT_DIR, "metrics.json")))
    sum_by_condition(M)
    gt = pd.read_pickle(os.path.join(T.OUT_DIR, "gt_table.pkl"))
    tt = pd.read_pickle(os.path.join(T.OUT_DIR, "teacher_table.pkl"))
    for r in T.RUNS:
        if f"{r}_ok" not in gt:
            gt[f"{r}_ok"] = False
    sel_all = json.load(open(os.path.join(T.FIG_DIR, "frames_selected.json")))
    sel = [s for s in sel_all if s["kind"] in ("day_near", "fail_speed_error")]
    infos = pickle.load(open(T.INFO_VAL, "rb"))["infos"]
    by_tok = {i["token"]: i for i in infos}
    toks = [s["token"] for s in sel]
    from build_table import build_radar_index, _radar_points
    radar, cond = build_radar_index([by_tok[t] for t in toks])
    preds = {}
    for m in MODELS:
        d = pickle.load(open(os.path.join(T.OUT_DIR, "model_preds", f"{m}_s0.pkl"), "rb"))["preds"]
        preds[m] = {t: d[t] for t in toks}
    for s in sel:
        info = by_tok[s["token"]]
        frame_figure(s, info, gt, tt, preds, _radar_points(radar[s["token"]]), cond[info["scene_token"]])
    json.dump(RESULTS, open(os.path.join(HERE, "teacher_figs_report.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
