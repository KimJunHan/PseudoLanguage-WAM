# 수정(2026-12-01): 사용자 지시 "교사 Qwen 인지 depth·속도·동적 객체 이미지 + LiDAR·레이더 비교" — 새 파일(CPU 전용).
"""그림: (1) 대표 val 프레임 6 장 + 실패 2 장(선택 규칙 §2 M9, sha1 고정), (2) 요약 그림.
  python tools/teacher_geometry_sensors/figures.py
출력: docs/figures/teacher_geometry_20261201/*.png, *.pdf, frames_selected.json
"""
import hashlib
import json
import math
import os
import pickle
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tg_common as T  # noqa: E402
from analyze import teacher_vel  # noqa: E402

# 수정(2026-12-01 사용자 결정): 본문 모델 = 이전 언어 최종(lang), 언어+DN 은 대기(--main lang_dn --suffix _dn 판으로 보존).
# 색은 발표 팔레트 청색 계열(남색·파랑·하늘·연하늘·회색)로 통일, 교사/GT/LiDAR/레이더는 명도·선 모양·마커·빗금으로 구분.
NAVY, BLUE, SKY, PALE = "#0B2E59", "#1F5FA8", "#4A90D9", "#DCE8F7"
G_DARK, G_MID, G_LIGHT, INK = "#555555", "#8C8C8C", "#BDBDBD", "#1A1A1A"
MAIN = "lang"
SUFFIX = ""
COL = dict(teacher=SKY, lang=NAVY, lang_dn=NAVY, lidar_tok=BLUE, radar_tok=G_MID, radar=G_DARK, gt=INK, lidar=G_LIGHT)
MK = dict(lang="o", lang_dn="o", lidar_tok="^", radar_tok="D")
# 막대: (채움, 빗금, 테두리/빗금색)
BAR = dict(teacher=(SKY, "", SKY), teacher_cv=(PALE, "///", SKY), label=(G_LIGHT, "", G_LIGHT),
           lang=(NAVY, "", NAVY), lang_dn=(NAVY, "", NAVY), lidar_tok=(BLUE, "", BLUE), radar_tok=(PALE, "xxx", NAVY),
           radar=(G_MID, "...", G_DARK), oracle_cv=(INK, "", INK), zero=("white", "---", G_MID))
# 선: (색, 선 모양, 마커)
LINE = dict(teacher=(SKY, "--", "s"), teacher_lidar=(SKY, ":", "s"), lang=(NAVY, "-", "o"), lang_dn=(NAVY, "-", "o"),
            lidar_tok=(BLUE, "-.", "^"), radar_tok=(G_MID, ":", "D"), lidar_ref=(G_LIGHT, "--", None))
LBL = dict(teacher="Teacher (Qwen2-VL-2B, camera-only)", lang="Language (final)", lang_dn="Language+DN (pending)",
           lidar_tok="LiDAR-token model", radar_tok="Radar-token model", radar="Radar sensor (Doppler)", gt="GT")
SHORTM = dict(lang="Lang", lang_dn="L+DN", lidar_tok="LiDARtk", radar_tok="Radartk")


def models_fig():
    return [MAIN, "lidar_tok", "radar_tok"]


def bar(ax, x, h, key, label=None):
    k = key[:-3] if key.endswith("_cv") and key[:-3] in BAR and key not in BAR else key
    fc, hatch, ec = BAR[k]
    ax.bar(x, h, width=0.85, color=fc, hatch=hatch, edgecolor=ec, lw=0.8, label=label)


def blues():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("pres_blues", ["#FFFFFF", PALE, SKY, BLUE, NAVY])
CLS_H = dict(car=1.6, truck=3.0, bus=3.3, trailer=3.5, construction_vehicle=3.0, pedestrian=1.75, motorcycle=1.5,
             bicycle=1.3, traffic_cone=0.8, barrier=1.0)
SHORT = dict(car="car", truck="truck", bus="bus", trailer="trailer", construction_vehicle="cv", pedestrian="ped",
             motorcycle="moto", bicycle="bike", traffic_cone="cone", barrier="barrier")
HEAD_DEG = dict(T.SEC_DEG)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.edgecolor": "#888888", "savefig.dpi": 150})


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(T.FIG_DIR, f"{name}{SUFFIX}.{ext}"), bbox_inches="tight")
    plt.close(fig)


def h(tok):
    return hashlib.sha1(tok.encode()).hexdigest()


# ------------------------------------------------------------------ 프레임 선택(M9)
def select_frames(gt, tt):
    m = gt[gt.t_idx >= 0]
    per = m.groupby("token").agg(n=("r_gt", "size"), rmed=("r_gt", "median"), cond=("cond", "first"))
    per = per[per.n >= 4]
    sel = []
    for c in ("day", "rain", "night"):
        for lo, hi, tag in ((0, 15, "near"), (15, 999, "far")):
            s = per[(per.cond == c) & (per.rmed >= lo) & (per.rmed < hi)]
            if len(s) == 0:
                sel.append(dict(kind=f"{c}_{tag}", token=None, note="해당 칸 표본 없음"))
                continue
            tok = min(s.index, key=h)
            sel.append(dict(kind=f"{c}_{tag}", token=tok, n_matched=int(s.loc[tok, "n"]), r_median=float(s.loc[tok, "rmed"])))
    # F1: 교사 칸 ≥ 4, 2 m 짝 비율 ≤ 0.25
    ts = tt.groupby("token").agg(n=("matched2", "size"), p=("matched2", "mean"))
    f1 = ts[(ts.n >= 4) & (ts.p <= 0.25)]
    used = {x["token"] for x in sel}
    tok = min([t for t in f1.index if t not in used], key=h)
    sel.append(dict(kind="fail_low_precision", token=tok, n_slots=int(f1.loc[tok, "n"]), precision=float(f1.loc[tok, "p"]),
                    pool=int(len(f1))))
    # F2: GT 이동 짝 물체의 교사 속력 오차 평균 상위 5 %
    mv = m[np.hypot(m.vx, m.vy) >= T.MOVE_TH].copy()
    mv["e"] = np.abs(mv.t_speed - np.hypot(mv.vx, mv.vy))
    pe = mv.groupby("token").e.mean()
    thr = pe.quantile(0.95)
    pool = pe[pe >= thr]
    used = {x["token"] for x in sel}
    tok = min([t for t in pool.index if t not in used], key=h)      # 이미 뽑힌 표본 제외(§9 기록)
    sel.append(dict(kind="fail_speed_error", token=tok, mean_speed_err=float(pe[tok]), threshold=float(thr), pool=int(len(pool))))
    return sel


# ------------------------------------------------------------------ 투영·그리기
def project(info, cam, pts):
    c = info["cams"][cam]
    R = np.asarray(c["sensor2lidar_rotation"]); t = np.asarray(c["sensor2lidar_translation"])
    p = (pts - t) @ R            # 라이다 → 카메라
    K = np.asarray(c["cam_intrinsic"])
    z = p[:, 2]
    uv = (p @ K.T)[:, :2] / np.maximum(z[:, None], 1e-6)
    return uv, z


EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]


def draw_box_img(ax, info, cam, corners, color, ls="-", lw=1.2):
    uv, z = project(info, cam, corners)
    if (z < 0.5).any():
        return None
    W, H = 1600, 900
    if uv[:, 0].max() < 0 or uv[:, 0].min() > W or uv[:, 1].max() < 0 or uv[:, 1].min() > H:
        return None
    for a, b in EDGES:
        ax.plot(uv[[a, b], 0], uv[[a, b], 1], color=color, lw=lw, ls=ls)
    return uv


def teacher_box(o, zg):
    yaw_b = HEAD_DEG.get(o["t_heading"], 0) if isinstance(o["t_heading"], str) else 0
    # 방위(시계 방향, 0 = 앞) → 라이다 yaw(+x 기준 반시계): 방향벡터 (sin b, cos b)
    yaw = math.atan2(math.cos(math.radians(yaw_b)), math.sin(math.radians(yaw_b)))
    hh = CLS_H.get(o["name"], 1.5)
    return np.array([o["t_x"], o["t_y"], zg + hh / 2, o["t_l"], o["t_w"], hh, yaw])


def frame_figure(sel, infos_by_tok, gt, tt, preds, radar_idx):
    tok = sel["token"]
    info = infos_by_tok[tok]
    g = gt[gt.token == tok]
    zg = -float(info["lidar2ego_translation"][2])           # 지면 ≈ 라이다 아래 장착 높이
    fig = plt.figure(figsize=(18, 10.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[0.62, 1.55], hspace=0.10, wspace=0.04, top=0.93, bottom=0.04)
    cams = ["CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT"]
    tm = g[g.t_idx >= 0]
    tun = tt[(tt.token == tok) & (~tt.matched2)]
    for ci_, cam in enumerate(cams):
        ax = fig.add_subplot(gs[0, ci_])
        ax.imshow(Image.open(os.path.join(T.ROOT, info["cams"][cam]["data_path"])))
        ax.set_xlim(0, 1600); ax.set_ylim(900, 0); ax.axis("off"); ax.set_title(cam, fontsize=9)
        for _, r in g.iterrows():
            b = np.array([r.x, r.y, r.z, r.l, r.w, r.h, r.yaw])
            uv = draw_box_img(ax, info, cam, T.box_corners(b), COL["gt"], lw=1.0)
            if uv is not None and r.t_idx >= 0:
                u0 = uv[4:, 0].mean(); v0 = uv[4:, 1].min()
                if 0 <= u0 <= 1600 and 20 <= v0 <= 900:
                    ax.text(u0, v0 - 4, f"GT {r.r_gt:.1f}m {math.hypot(r.vx, r.vy):.1f}m/s", color="white", fontsize=7,
                            ha="center", va="bottom", clip_on=True, bbox=dict(fc=COL["gt"], ec="none", alpha=0.8, pad=1))
        for _, r in tm.iterrows():
            o = dict(name=r["name"], t_x=r.t_x, t_y=r.t_y, t_l=r.t_l, t_w=r.t_w, t_heading=r.t_heading)
            b = teacher_box(o, zg)
            uv = draw_box_img(ax, info, cam, T.box_corners(b), COL["teacher"], ls="--", lw=1.4)
            if uv is not None:
                u0 = uv[:4, 0].mean(); v0 = uv[:4, 1].max()
                u0 = min(max(u0, 60), 1540); v0 = min(v0, 860)
                ax.text(u0, v0 + 4, f"T {math.hypot(r.t_x, r.t_y):.1f}m {r.t_speed:.1f}m/s", color="white", fontsize=7,
                        ha="center", va="top", clip_on=True, bbox=dict(fc=COL["teacher"], ec="none", alpha=0.9, pad=1))
                if r.t_motion == "moving" and np.isfinite(r.t_dx1):
                    a = np.array([[r.t_x, r.t_y, zg], [r.t_x + r.t_dx1, r.t_y + r.t_dy1, zg]])
                    uva, za = project(info, cam, a)
                    if (za > 0.5).all():
                        ax.annotate("", xy=uva[1], xytext=uva[0], arrowprops=dict(arrowstyle="->", color=COL["teacher"], lw=2))
        for _, r in tun.iterrows():
            o = dict(name=r["name"], t_x=r.x, t_y=r.y, t_l=1.0, t_w=1.0, t_heading=None)
            b = teacher_box(o, zg)
            draw_box_img(ax, info, cam, T.box_corners(b), SKY, ls=":", lw=1.2)
    # BEV
    ax = fig.add_subplot(gs[1, :2])
    pts = np.fromfile(os.path.join(T.ROOT, info["lidar_path"]), dtype=np.float32).reshape(-1, 5)
    keep = (pts[:, 2] > zg + 0.25) & (pts[:, 2] < zg + 3.0)
    ax.scatter(pts[keep, 0], pts[keep, 1], s=0.5, c=G_MID, alpha=0.5, lw=0, rasterized=True, label="LiDAR (above ground)")
    rp, rv, ro = radar_idx
    if len(rp):
        ax.scatter(rp[:, 0], rp[:, 1], s=14, c=COL["radar"], marker="s", lw=0, label="Radar point (arrow = Doppler vel, 1 s)")
        mv = np.linalg.norm(rv, axis=1) > 0.3
        ax.quiver(rp[mv, 0], rp[mv, 1], rv[mv, 0], rv[mv, 1], color=COL["radar"], angles="xy", scale_units="xy", scale=1,
                  width=0.0025)
    for _, r in g.iterrows():
        cn = T.box_corners(np.array([r.x, r.y, r.z, r.l, r.w, r.h, r.yaw]))[:4, :2]
        ax.add_patch(Polygon(cn, closed=True, fill=False, ec=COL["gt"], lw=1.0))
        if np.isfinite(r.vx) and math.hypot(r.vx, r.vy) >= T.MOVE_TH:
            ax.annotate("", xy=(r.x + r.vx, r.y + r.vy), xytext=(r.x, r.y), arrowprops=dict(arrowstyle="->", color=COL["gt"], lw=1))
    for _, r in tm.iterrows():
        o = dict(name=r["name"], t_x=r.t_x, t_y=r.t_y, t_l=r.t_l, t_w=r.t_w, t_heading=r.t_heading)
        cn = T.box_corners(teacher_box(o, zg))[:4, :2]
        ax.add_patch(Polygon(cn, closed=True, fill=False, ec=COL["teacher"], lw=1.6, ls="--"))
        if np.isfinite(r.t_dx3):
            fx = [r.t_x] + [r.t_x + r[f"t_dx{k}"] for k in (1, 2, 3)]; fy = [r.t_y] + [r.t_y + r[f"t_dy{k}"] for k in (1, 2, 3)]
            ax.plot(fx, fy, color=COL["teacher"], lw=1.4, marker="o", ms=3)
        ax.plot([r.t_x, r.x], [r.t_y, r.y], color=COL["teacher"], lw=0.6, alpha=0.6)
    tsl = tt[tt.token == tok]
    ax.scatter(tsl[~tsl.matched2].x, tsl[~tsl.matched2].y, marker="x", s=40, c=SKY, lw=1.6, label="Teacher slot, unmatched (2 m)")
    R, t = T.lidar2global(info)
    for m in models_fig():
        pr = preds[m].get(tok)
        if pr is None or len(pr["score"]) == 0:
            continue
        pl = (pr["xyz"] - t) @ R
        vl = np.concatenate([pr["vel"], np.zeros((len(pl), 1))], 1) @ R
        ax.scatter(pl[:, 0], pl[:, 1], s=16, marker=MK[m],
                   facecolors="none", edgecolors=COL[m], lw=1.5 if m == MAIN else 1.0, label=f"{LBL[m]} (seed 0, score≥0.3)")
        mv = np.linalg.norm(vl[:, :2], axis=1) >= T.MOVE_TH
        ax.quiver(pl[mv, 0], pl[mv, 1], vl[mv, 0], vl[mv, 1], color=COL[m], angles="xy", scale_units="xy", scale=1, width=0.002)
    ax.add_patch(Polygon(np.array([[-0.9, -1.0], [0.9, -1.0], [0.9, 3.0], [-0.9, 3.0]]), closed=True, fc=G_DARK, ec="none"))
    for rad in (10, 20, 30, 50):
        ax.add_patch(plt.Circle((0, 0), rad, fill=False, ls=":", ec="#bbbbbb", lw=0.7))
    ax.set_xlim(-42, 42); ax.set_ylim(-28, 56); ax.set_aspect("equal")
    ax.set_xlabel("x right [m] (LiDAR frame)"); ax.set_ylabel("y forward [m]")
    from matplotlib.lines import Line2D
    hd, lb = ax.get_legend_handles_labels()
    hd += [Line2D([], [], color=COL["gt"], lw=1), Line2D([], [], color=COL["teacher"], lw=1.6, ls="--", marker="o", ms=3)]
    lb += ["GT box (arrow = velocity, 1 s)", "Teacher object (dashed) + 1/2/3 s future"]
    ax.legend(hd, lb, loc="lower left", fontsize=7, framealpha=0.9)
    # 표
    ax2 = fig.add_subplot(gs[1, 2]); ax2.axis("off")
    hdr = ["cls", "r_GT", "r_Lmin", "r_T", "|v*|", "vr*", "vr rad", "|v_T|"] + [SHORTM[m] for m in models_fig()]
    rows = []
    for _, r in tm.sort_values("r_gt").iterrows():
        vr_gt = (r.vx * r.radar_ux + r.vy * r.radar_uy) if r.n_radar > 0 else np.nan
        f = lambda v: "–" if not np.isfinite(v) else f"{v:.1f}"  # noqa: E731
        mv = lambda m: f(math.hypot(r[f"{m}_s0_vx"], r[f"{m}_s0_vy"])) if r[f"{m}_s0_ok"] else "miss"  # noqa: E731
        rows.append([SHORT[r["name"]], f(r.r_gt), f(r.r_lidar_min), f(math.hypot(r.t_x, r.t_y)), f(math.hypot(r.vx, r.vy)),
                     f(vr_gt), f(r.radar_vr), f(r.t_speed), ] + [mv(m) for m in models_fig()])
    if rows:
        tb = ax2.table(cellText=rows, colLabels=hdr, loc="upper center", cellLoc="center")
        tb.auto_set_font_size(False); tb.set_fontsize(7); tb.scale(1.0, 1.3)
    n_slots = len(tsl)
    ax2.set_title(f"Teacher-matched objects (2 m, class-aware): {len(tm)}/{n_slots} slots\n"
                  "m, m/s; vr = radial velocity (GT / radar); last 3 = |v| of models (seed 0)", fontsize=8)
    ax2.text(0.0, 0.02, "r_L,min = nearest LiDAR return inside GT box.\nTeacher box height is assumed per class (teacher outputs BEV only).\n"
             "Light-blue dotted box / × = teacher slot without a same-class GT within 2 m.", transform=ax2.transAxes, fontsize=7, va="bottom")
    fig.suptitle(f"nuScenes val {sel['kind']} — sample {tok[:8]} ({info['scene_token'][:6]}, {G_COND[info['scene_token']]})", fontsize=11)
    save(fig, f"frame_{sel['kind']}")


G_COND = {}


# ------------------------------------------------------------------ 요약 그림
def summary_figs(gt, M):
    D = gt[gt.t_idx >= 0].copy()
    D["r_t"] = np.hypot(D.t_x, D.t_y)
    # (a) 거리 산점
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, ref, nm in ((axs[0], D.r_gt, "GT box-center distance r_GT [m]"), (axs[1], D.r_lidar_cen, "LiDAR in-box centroid distance r_L,cen [m]"),
                        (axs[2], D.r_lidar_min, "Nearest LiDAR return in box r_L,min [m]")):
        ok = np.isfinite(ref)
        hb = ax.hexbin(ref[ok], D.r_t[ok], gridsize=60, extent=(0, 57, 0, 57), mincnt=1, cmap=blues(), bins="log")
        ax.plot([0, 57], [0, 57], color="#555555", lw=0.8, ls="--")
        ax.set_xlabel(nm); ax.set_ylabel("Teacher distance r_T [m]"); ax.set_aspect("equal")
        e = np.abs(D.r_t[ok] - ref[ok])
        ax.set_title(f"n={ok.sum()}, mean |err| = {e.mean():.2f} m", fontsize=9)
    fig.colorbar(hb, ax=axs, shrink=0.8, label="objects (log)")
    fig.suptitle("Teacher-perceived depth vs GT and LiDAR (val, class-aware 2 m match)")
    save(fig, "sum_distance_scatter")
    # (b) 거리 구간별 오차
    bins = list(M["dist"]["by_bin"].keys())
    fig, ax = plt.subplots(figsize=(8, 4.2))
    series = [("T_vs_GT_abs", "Teacher vs GT", "teacher"), ("T_vs_Lcen_abs", "Teacher vs LiDAR centroid", "teacher_lidar")] + \
        [(f"{m}_vs_GT_abs", LBL[m] + " vs GT", m) for m in models_fig()] + \
        [("Lcen_vs_GT_abs", "LiDAR centroid vs GT (sensor ref.)", "lidar_ref")]
    x = np.arange(len(bins))
    for key, nm, st in series:
        c, ls, mk = LINE[st]
        y = [M["dist"]["by_bin"][b][key]["mean"] for b in bins]
        lo = [M["dist"]["by_bin"][b][key]["lo"] for b in bins]; hi = [M["dist"]["by_bin"][b][key]["hi"] for b in bins]
        ax.plot(x, y, color=c, ls=ls, lw=2, marker=mk, ms=5, mfc="white" if st == "radar_tok" else c, label=nm)
        ax.fill_between(x, lo, hi, color=c, alpha=0.12, lw=0)
    ax.set_xticks(x); ax.set_xticklabels([f"{b} m\n(n={M['dist']['by_bin'][b]['n']})" for b in bins])
    ax.set_ylabel("|distance error| [m]  (95% scene-bootstrap CI)"); ax.legend(fontsize=7)
    ax.set_title("Depth error by GT distance (teacher-matched objects)")
    save(fig, "sum_distance_by_bin")
    # (c) 속력 산점
    V = D[np.isfinite(D.vx)].copy()
    tvx, tvy = teacher_vel(V)
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.6))
    hb = axs[0].hexbin(np.hypot(V.vx, V.vy), V.t_speed, gridsize=50, extent=(0, 15, 0, 15), mincnt=1, cmap=blues(), bins="log")
    axs[0].plot([0, 15], [0, 15], color="#555555", lw=0.8, ls="--"); axs[0].set_aspect("equal")
    axs[0].set_xlabel("GT speed |v*| [m/s]"); axs[0].set_ylabel("Teacher speed [m/s]"); axs[0].set_title(f"Teacher vs GT speed (n={len(V)})", fontsize=9)
    Rr = V[V.n_radar > 0]
    tvx_r, tvy_r = teacher_vel(Rr)
    vr_t = tvx_r * Rr.radar_ux + tvy_r * Rr.radar_uy
    axs[1].scatter(Rr.radar_vr, vr_t, s=3, alpha=0.25, c=COL["teacher"], lw=0, rasterized=True)
    axs[1].plot([-15, 15], [-15, 15], color="#555555", lw=0.8, ls="--"); axs[1].set_xlim(-15, 15); axs[1].set_ylim(-15, 15); axs[1].set_aspect("equal")
    axs[1].set_xlabel("Radar Doppler radial velocity v_r (median in box) [m/s]"); axs[1].set_ylabel("Teacher velocity projected on line of sight [m/s]")
    axs[1].set_title(f"Teacher vs radar, radial component (n={len(Rr)})", fontsize=9)
    fig.colorbar(hb, ax=axs[0], shrink=0.8, label="objects (log)")
    save(fig, "sum_speed_scatter")
    # (d) 방법별 속력·AVE 막대
    keys = [("teacher", "Teacher"), ("label", "Label quantization floor")] + [(m, LBL[m]) for m in models_fig()]
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.4), sharey=False)
    for ax, sub, ttl in ((axs[0], "common", "all"), (axs[1], "common_moving", "GT moving (≥0.5 m/s)"), (axs[2], "common_static", "GT static")):
        b = M["vel"][sub]
        for gi, met in enumerate(("speed", "ave")):
            for ki, (k, nm) in enumerate(keys):
                d = b[f"{k}_{met}"]
                xx = gi * (len(keys) + 1) + ki
                bar(ax, xx, d["mean"], k, nm if gi == 0 else None)
                ax.errorbar(xx, d["mean"], yerr=[[d["mean"] - d["lo"]], [d["hi"] - d["mean"]]], color="#333333", lw=0.8, capsize=2)
        ax.set_xticks([(len(keys) - 1) / 2, len(keys) + 1 + (len(keys) - 1) / 2]); ax.set_xticklabels(["speed error", "velocity error (AVE)"])
        ax.set_ylabel("m/s"); ax.set_title(f"{ttl}: n={b['n']}", fontsize=9)
    axs[0].legend(fontsize=7)
    fig.suptitle("Velocity error on the common object set (teacher ∩ all 12 model runs matched); models = 3-seed mean")
    save(fig, "sum_velocity_bars")
    # (e) 레이더 시선 속도 막대
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    kk = [("radar", LBL["radar"], None), ("teacher", "Teacher", None)] + [(m, LBL[m], None) for m in models_fig()]
    for gi, sub in enumerate(("common", "common_moving", "common_static")):
        b = M["radar"][sub]
        for ki, (k, nm, c) in enumerate(kk):
            d = b[k]; xx = gi * (len(kk) + 1) + ki
            bar(ax, xx, d["mean"], k, nm if gi == 0 else None)
            ax.errorbar(xx, d["mean"], yerr=[[d["mean"] - d["lo"]], [d["hi"] - d["mean"]]], color="#333333", lw=0.8, capsize=2)
    ax.set_xticks([gi * (len(kk) + 1) + (len(kk) - 1) / 2 for gi in range(3)])
    ax.set_xticklabels([f"{n}\n(n={M['radar'][s]['n']})" for n, s in (("all", "common"), ("GT moving", "common_moving"), ("GT static", "common_static"))])
    ax.set_ylabel("|v_r − v_r*| [m/s]"); ax.legend(fontsize=7); ax.set_title("Radial-velocity error vs GT (objects with ≥1 radar return)")
    save(fig, "sum_radar_radial_bars")
    # (f) 동적/정적 혼동
    items = [("teacher", "Teacher", M["dyn"]["radar_subset"]["teacher"])] + \
        [(m, LBL[m], M["dyn"]["radar_subset"][m]) for m in models_fig()] + \
        [("radar", LBL["radar"] + "\n|v_r|≥0.5", M["dyn"]["radar_subset"]["radar"])]
    fig, axs = plt.subplots(1, len(items), figsize=(3.1 * len(items), 3.4))
    for ax, (k, nm, b) in zip(axs, items):
        c = b["confusion"]; mat = np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]], float)
        rn = mat / mat.sum(1, keepdims=True)
        ax.imshow(rn, cmap=blues(), vmin=0, vmax=1); ax.grid(False)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{rn[i, j]:.2f}\n({int(mat[i, j])})", ha="center", va="center", color="white" if rn[i, j] > 0.6 else "#222222", fontsize=8)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["pred static", "pred moving"]); ax.set_yticks([0, 1])
        ax.set_yticklabels(["GT static", "GT moving"] if k == "teacher" else ["", ""])
        ax.set_title(f"{nm}\nbal. acc {b['balanced_acc']:.3f}", fontsize=8)
    fig.suptitle(f"Dynamic/static classification (common set ∩ radar-observed, n={M['dyn']['radar_subset']['n']}; GT moving = |v*|≥0.5 m/s)", fontsize=10)
    save(fig, "sum_dynamic_confusion")
    # (g) 변위
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
    kk = [("teacher", "Teacher answer", None), ("teacher_cv", "Teacher own const-vel", None)] + \
        [(f"{m}_cv", LBL[m] + " const-vel", None) for m in models_fig()] + [("oracle_cv", "Oracle const-vel (v*)", None), ("zero", "Zero motion", None)]
    for ax, sub in zip(axs, ("moving", "static")):
        b = M["disp"][sub]
        for k in (1, 2, 3):
            for ki, (key, nm, c) in enumerate(kk):
                d = b[f"{key}_{k}"]; xx = (k - 1) * (len(kk) + 1) + ki
                bar(ax, xx, d["mean"], key, nm if k == 1 else None)
                ax.errorbar(xx, d["mean"], yerr=[[d["mean"] - d["lo"]], [d["hi"] - d["mean"]]], color="#333333", lw=0.8, capsize=2)
        ax.set_xticks([(k - 1) * (len(kk) + 1) + (len(kk) - 1) / 2 for k in (1, 2, 3)]); ax.set_xticklabels(["1 s", "2 s", "3 s"])
        ax.set_ylabel("displacement error [m]"); ax.set_title(f"GT {sub}: n={b['n']}", fontsize=9)
    axs[0].legend(fontsize=7)
    fig.suptitle("Future displacement error (position error excluded); common set with complete 3 s GT future")
    save(fig, "sum_displacement_bars")
    # (h) 조건별
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.9))
    conds = ["day", "rain", "night"]
    for ci_, c in enumerate(conds):
        d = M["dist"]["by_cond"][c]
        ents = ["teacher"] + models_fig()
        for ki, ent in enumerate(ents):
            e = d["T_vs_GT_abs" if ent == "teacher" else f"{ent}_vs_GT_abs"]; xx = ci_ * 5 + ki
            bar(axs[0], xx, e["mean"], ent, ("Teacher" if ent == "teacher" else LBL[ent]) if ci_ == 0 else None)
            axs[0].errorbar(xx, e["mean"], yerr=[[e["mean"] - e["lo"]], [e["hi"] - e["mean"]]], color="#333333", lw=0.8, capsize=2)
        v = M["vel"]["by_cond"][c]
        for ki, ent in enumerate(ents):
            e = v[f"{ent}_ave"]; xx = ci_ * 5 + ki
            bar(axs[1], xx, e["mean"], ent)
            axs[1].errorbar(xx, e["mean"], yerr=[[e["mean"] - e["lo"]], [e["hi"] - e["mean"]]], color="#333333", lw=0.8, capsize=2)
        y = M["dyn"]["by_cond"][c]
        for ki, ent in enumerate(ents):
            bar(axs[2], ci_ * 5 + ki, y[ent]["balanced_acc"], ent)
    for ax, yl, tt_ in ((axs[0], "|r − r_GT| [m]", "Depth error"), (axs[1], "AVE [m/s]", "Velocity error (common set)"),
                        (axs[2], "balanced accuracy", "Dynamic/static (common set)")):
        ax.set_xticks([1.5, 6.5, 11.5]); ax.set_xticklabels([f"{c}\n(n={M['vel']['by_cond'][c]['n']})" for c in conds]); ax.set_ylabel(yl); ax.set_title(tt_, fontsize=9)
    axs[2].set_ylim(0.5, 1.0)
    axs[0].legend(fontsize=7)
    fig.suptitle("By weather / lighting (scene description: night ⊃ night-rain, rain = daytime rain)")
    save(fig, "sum_by_condition")


def main():
    import argparse
    global MAIN, SUFFIX
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", default="lang", choices=["lang", "lang_dn"])
    ap.add_argument("--suffix", default="")
    a = ap.parse_args()
    MAIN, SUFFIX = a.main, a.suffix
    os.makedirs(T.FIG_DIR, exist_ok=True)
    gt = pd.read_pickle(os.path.join(T.OUT_DIR, "gt_table.pkl"))
    tt = pd.read_pickle(os.path.join(T.OUT_DIR, "teacher_table.pkl"))
    M = json.load(open(os.path.join(T.OUT_DIR, "metrics.json")))
    for r in T.RUNS:
        if f"{r}_ok" not in gt:
            gt[f"{r}_ok"] = False
    summary_figs(gt, M)
    sel = select_frames(gt, tt)
    json.dump(sel, open(os.path.join(T.FIG_DIR, f"frames_selected{SUFFIX}.json"), "w"), indent=1)
    infos = pickle.load(open(T.INFO_VAL, "rb"))["infos"]
    by_tok = {i["token"]: i for i in infos}
    toks = [s["token"] for s in sel if s["token"]]
    from build_table import build_radar_index, _radar_points
    radar, cond = build_radar_index([by_tok[t] for t in toks])
    G_COND.update(cond)
    preds = {}
    for m in models_fig():
        d = pickle.load(open(os.path.join(T.OUT_DIR, "model_preds", f"{m}_s0.pkl"), "rb"))["preds"]
        preds[m] = {t: d[t] for t in toks}
    for s in sel:
        if s["token"] is None:
            continue
        frame_figure(s, by_tok, gt, tt, preds, _radar_points(radar[s["token"]]))
        print("frame", s["kind"], s["token"])


if __name__ == "__main__":
    main()
