"""논문용 단계별 그림(Fig. 1–8) + 수치(stats.json) 생성.  sv 컨테이너에서:
  sonata/slam/.venv/bin/python sonata/hdmap/paper/make_figures.py
출력: sonata/hdmap/paper/figs/figN_*.pdf (벡터) + .png (300 dpi), stats.json.  Fig. 9 (CARLA 주행) 는 fig9_carla.py (lanelet2 필요, 시스템 python3)."""
import os, json, pickle, glob, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle
from matplotlib.lines import Line2D
from PIL import Image

R = "/workspace/sv/sonata/hdmap"; OUT = f"{R}/paper/figs"; os.makedirs(OUT, exist_ok=True)
for f in glob.glob(f"{R}/paper/fonts/*.ttf"): font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": ["DejaVu Sans", "NanumGothic"], "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
                     "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42, "axes.linewidth": 0.6,
                     "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
XO, YO = 199000.0, 556000.0
S = {}

def save(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf"); fig.savefig(f"{OUT}/{name}.png", dpi=300); plt.close(fig); print("saved", name, flush=True)

def scalebar(ax, x, y, L=50, lw=2, txt=None):
    ax.plot([x, x + L], [y, y], color="k", lw=lw, solid_capstyle="butt"); ax.text(x + L / 2, y + L * 0.12, txt or f"{L} m", ha="center", va="bottom", fontsize=7)

def no_ticks(ax):
    ax.set_xticks([]); ax.set_yticks([])

# ---------------------------------------------------------------- Fig.1 pipeline
fig, ax = plt.subplots(figsize=(7.2, 2.6)); ax.set_xlim(0, 100); ax.set_ylim(0, 36); ax.axis("off")
boxes = [("S0  Data", "Sonata bag: VLP-32C,\n6 cameras, RTK-INS", "#e8eef7"), ("S1  SLAM", "GLIM LiDAR-IMU\n+ GNSS prior", "#e8eef7"),
         ("S2  Georeference", "SE(3) fit to RTK-fixed,\nEPSG:5186, 5 cm voxels", "#e8eef7"), ("S3  3D auto-label", "ground / marking / curb /\nobject / high", "#eaf5ea"),
         ("S4  RGB semantics", "Mask2Former (Vistas)\n→ BEV road voting", "#eaf5ea"), ("S5  Vector map", "drivable area,\nroad boundaries", "#fdf0e3"),
         ("S6  Lanelet2", "bound refinement\nto LiDAR curbs", "#fdf0e3"), ("S7  Deployment", "Autoware / CARLA,\nHiP-AD map infos", "#f6e8f3")]
w, h, gx = 21.0, 12.5, 4.9
for i, (hd, t, c) in enumerate(boxes):
    r, k = divmod(i, 4); x = 1 + k * (w + gx); y = 20.5 - r * 18
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=1.0", fc=c, ec="#555", lw=0.7))
    ax.text(x + w / 2, y + h - 3.0, hd, ha="center", va="center", fontsize=7.2, fontweight="bold")
    ax.text(x + w / 2, y + 4.4, t, ha="center", va="center", fontsize=6.4, linespacing=1.25)
    if k < 3: ax.annotate("", (x + w + gx - 0.3, y + h / 2), (x + w + 0.4, y + h / 2), arrowprops=dict(arrowstyle="-|>", lw=0.8, color="#333"))
xe = 1 + 3 * (w + gx) + w / 2; ym = 17.75; ax.plot([xe, xe, 1 + w / 2], [20.2, ym, ym], color="#333", lw=0.8)
ax.annotate("", (1 + w / 2, 15.4), (1 + w / 2, ym + 0.05), arrowprops=dict(arrowstyle="-|>", lw=0.8, color="#333"))
save(fig, "fig1_pipeline")
# ---------------------------------------------------------------- Fig.2 SLAM / georef accuracy
T = np.loadtxt(f"{R}/s3_georef/full/traj_5186.tum"); F = np.loadtxt(f"{R}/s3_georef/ref_rtk_fixed.tum"); Aall = np.loadtxt(f"{R}/s3_georef/ref_all.tum")
L = json.load(open(f"{R}/s3_georef/full/levels.json")); t0 = T[0, 0]
ug = np.zeros(len(T), bool)
for u0, u1 in L["underground"]: ug |= (T[:, 0] >= u0) & (T[:, 0] <= u1)
j = np.clip(np.searchsorted(F[:, 0], T[:, 0]), 1, len(F) - 1); jj = np.where(np.abs(F[j, 0] - T[:, 0]) < np.abs(F[j - 1, 0] - T[:, 0]), j, j - 1)
ok = np.abs(F[jj, 0] - T[:, 0]) < 0.03; err = np.full(len(T), np.nan); err[ok] = np.linalg.norm(T[ok, 1:4] - F[jj[ok], 1:4], axis=1)
errxy = np.full(len(T), np.nan); errxy[ok] = np.linalg.norm(T[ok, 1:3] - F[jj[ok], 1:3], axis=1)
al = json.load(open(f"{R}/s3_georef/full/align_stats.json"))
S["slam"] = dict(frames=int(len(T)), duration_s=float(T[-1, 0] - t0), rtk_pairs=int(ok.sum()), rmse=float(np.sqrt(np.nanmean(err ** 2))), median=float(np.nanmedian(err)),
                 p95=float(np.nanpercentile(err, 95)), rmse_xy=float(np.sqrt(np.nanmean(errxy ** 2))), underground_frac=float(ug.mean()),
                 underground_intervals_s=[[round(a - t0), round(b - t0)] for a, b in L["underground"]], align=al)
fig = plt.figure(figsize=(7.2, 3.0)); gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.3], wspace=0.22)
ax = fig.add_subplot(gs[0]); ia = (Aall[:, 0] >= T[0, 0]) & (Aall[:, 0] <= T[-1, 0])
ax.plot(Aall[ia, 1], Aall[ia, 2], color="#bbbbbb", lw=0.8, label="RTK-INS (all)")
ax.scatter(T[~ug, 1], T[~ug, 2], s=0.15, color="#1f5fa8", label="GLIM, surface", rasterized=True)
ax.scatter(T[ug, 1], T[ug, 2], s=0.15, color="#d1495b", label="GLIM, underground", rasterized=True)
ax.set_aspect("equal"); ax.set_xlabel("E − 199000 [m]"); ax.set_ylabel("N − 556000 [m]"); ax.legend(loc="lower left", markerscale=12, frameon=False); ax.set_title("(a) trajectory, EPSG:5186")
ax.tick_params(length=2)
ax = fig.add_subplot(gs[1]); tt = T[:, 0] - t0
for u0, u1 in L["underground"]: ax.axvspan(u0 - t0, u1 - t0, color="#d1495b", alpha=0.12, lw=0)
ax.plot(tt, err, color="#1f5fa8", lw=0.4, rasterized=True); ax.set_ylim(0, 0.6); ax.set_xlim(0, tt[-1])
ax.set_xlabel("time [s]"); ax.set_ylabel("|p$_{GLIM}$ − p$_{RTK}$| [m]"); ax.set_title("(b) position error vs RTK-fixed")
ax.text(0.40, 0.97, f"RMSE {S['slam']['rmse']:.3f} m\nmedian {S['slam']['median']:.3f} m\np95 {S['slam']['p95']:.3f} m", transform=ax.transAxes, ha="right", va="top", fontsize=6.5,
        bbox=dict(fc="white", ec="#999", lw=0.5))
ax.text((L["underground"][0][0] + L["underground"][0][1]) / 2 - t0, 0.30, "underground parking\n(no RTK fix, excluded)", ha="center", va="top", fontsize=6.5, color="#a12a3a")
save(fig, "fig2_slam_georef")

# ---------------------------------------------------------------- 라벨 점군 로드 (Fig.3, 4)
import laspy
SKIP = os.environ.get("SKIP_LAS") == "1"   # 1 이면 Fig.3–5 (LAS 1.8 GB 로드) 건너뜀, stats 는 기존 값 유지
if SKIP: S.update({k: v for k, v in json.load(open(f"{R}/paper/stats.json")).items() if k in ("map", "labels", "seg")})
if not SKIP:
    las = laspy.read(f"{R}/s4_label/surface/labeled_5186.las")
    x, y, z, c = np.asarray(las.x), np.asarray(las.y), np.asarray(las.z), np.asarray(las.classification); it = np.asarray(las.intensity).astype(np.float32)
    cell = 0.15; x0, y0, x1, y1 = x.min(), y.min(), x.max(), y.max(); W, H = int((x1 - x0) / cell) + 1, int((y1 - y0) / cell) + 1
    ix = ((x - x0) / cell).astype(np.int32); iy = (H - 1 - ((y - y0) / cell)).astype(np.int32)
    ext = [x0 - XO, x1 - XO, y0 - YO, y1 - YO]
    cnt = np.zeros((H, W), np.float32); np.add.at(cnt, (iy, ix), 1)
    gm = (c == 1) | (c == 2); gc = np.zeros((H, W), np.float32); np.add.at(gc, (iy[gm], ix[gm]), 1)
    isum = np.zeros((H, W), np.float32); np.add.at(isum, (iy[gm], ix[gm]), it[gm]); imean = np.where(gc > 0, isum / np.maximum(gc, 1), np.nan)
    zmax = np.full((H, W), -np.inf, np.float32); np.maximum.at(zmax, (iy, ix), z.astype(np.float32)); zmax[np.isinf(zmax)] = np.nan
    zs = np.zeros((H, W), np.float32); np.add.at(zs, (iy[gm], ix[gm]), z[gm]); zg = np.where(gc > 0, zs / np.maximum(gc, 1), np.nan)
    S["map"] = dict(points=int(len(x)), voxel_m=0.05, extent_m=[float(x1 - x0), float(y1 - y0)], z_ground_range=[float(np.nanpercentile(zg, 1)), float(np.nanpercentile(zg, 99))])

    # ---------------------------------------------------------------- Fig.3 georeferenced map (intensity, height)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.75), gridspec_kw=dict(wspace=0.04))
    v = np.nanpercentile(imean, [2, 98]); im0 = axs[0].imshow(imean, extent=ext, cmap="gray", vmin=v[0], vmax=v[1], interpolation="nearest")
    axs[0].set_facecolor("black"); axs[0].set_title("(a) ground intensity (mean, 0.15 m)")
    zr = np.nanpercentile(zg, [1, 99]); im1 = axs[1].imshow(zg, extent=ext, cmap="terrain", vmin=zr[0], vmax=zr[1], interpolation="nearest"); axs[1].set_facecolor("white")
    axs[1].set_title("(b) ground height (ellipsoidal)"); cb = fig.colorbar(im1, ax=axs[1], fraction=0.035, pad=0.01); cb.set_label("z [m]"); cb.ax.tick_params(labelsize=6)
    for a in axs: no_ticks(a); a.set_aspect("equal")
    scalebar(axs[0], ext[0] + 15, ext[2] + 12, 50, txt="50 m"); axs[0].texts[-1].set_color("w"); axs[0].lines[-1].set_color("w")
    save(fig, "fig3_georef_map")

    # ---------------------------------------------------------------- Fig.4 3D labels
    cls = {1: ("ground", (0.55, 0.55, 0.55)), 2: ("marking", (0.98, 0.80, 0.10)), 3: ("low <0.5 m", (0.85, 0.45, 0.12)),
           4: ("object", (0.15, 0.35, 0.85)), 5: ("high >3 m", (0.2, 0.55, 0.25))}
    vote = np.zeros((6, H, W), np.int32)                 # 셀별 다수 클래스 (그리는 순서에 따른 왜곡 방지)
    np.add.at(vote, (c.astype(np.int64), iy, ix), 1)
    lab = vote.argmax(0); img = np.ones((H, W, 3), np.float32)
    for k in cls: img[lab == k] = cls[k][1]
    img[vote.sum(0) == 0] = 1.0; del vote
    fig = plt.figure(figsize=(7.2, 3.1)); gs = fig.add_gridspec(1, 3, width_ratios=[2.3, 1.0, 0.95], wspace=0.48)
    ax = fig.add_subplot(gs[0]); ax.imshow(img, extent=ext, interpolation="nearest"); no_ticks(ax); ax.set_title("(a) labelled map, majority class per 0.15 m cell")
    # 확대 창: 궤적 330 s 지점 (교차로·화단)
    tz = T[np.argmin(np.abs(T[:, 0] - t0 - 330)), 1:3]; zx0, zy0 = tz[0] - 25, tz[1] - 25
    ax.add_patch(Rectangle((zx0, zy0), 50, 50, fill=False, ec="red", lw=0.8)); scalebar(ax, ext[0] + 15, ext[2] + 12, 50)
    ax2 = fig.add_subplot(gs[1]); ax2.imshow(img, extent=ext, interpolation="nearest"); ax2.set_xlim(zx0, zx0 + 50); ax2.set_ylim(zy0, zy0 + 50); no_ticks(ax2)
    for s_ in ax2.spines.values(): s_.set_edgecolor("red")
    ax2.set_title("(b) zoom (50 m)")
    ax3 = fig.add_subplot(gs[2]); cnts = [int((c == k).sum()) for k in cls]; ax3.barh(range(5), np.array(cnts) / 1e6, color=[cls[k][1] for k in cls], ec="#333", lw=0.4)
    ax3.set_yticks(range(5)); ax3.set_yticklabels([cls[k][0] for k in cls], fontsize=6.5); ax3.invert_yaxis(); ax3.set_xlabel("voxels [×10$^6$]"); ax3.set_title("(c) class counts")
    for i_, v_ in enumerate(cnts): ax3.text(v_ / 1e6 + 0.3, i_, f"{v_ / 1e6:.1f}M", va="center", fontsize=6)
    ax3.set_xlim(0, max(cnts) / 1e6 * 1.35); ax3.spines[["top", "right"]].set_visible(False)
    S["labels"] = {cls[k][0]: int((c == k).sum()) for k in cls}
    save(fig, "fig4_labels")
    del las, x, y, z, c, it

    # ---------------------------------------------------------------- Fig.5 RGB segmentation + BEV vote
    prev = sorted(glob.glob(f"{R}/s4_label/seg_sample_map/preview/*.jpg"))
    pick = [p for p in prev if os.path.basename(p).split("_")[0] in ("cam0", "cam1", "cam3")]
    pick = [sorted([p for p in pick if f"/{cn}_" in p])[1] for cn in ("cam0", "cam1", "cam3")]
    V = np.load(f"{R}/s4_label/surface/rgb_votes.npz"); road, non = V["road"].astype(np.float32), V["nonroad"].astype(np.float32); tot = road + non
    ratio = np.where(tot >= 3, road / np.maximum(tot, 1), np.nan)
    vx0, vy0, vc = float(V["x0"]), float(V["y0"]), float(V["cell"]); vext = [vx0 - XO, vx0 - XO + ratio.shape[1] * vc, vy0 - YO, vy0 - YO + ratio.shape[0] * vc]
    meta = json.load(open(f"{R}/s4_label/seg/seg_meta.json")); nimg = sum(len(glob.glob(f"{R}/s4_label/seg/cam{i}/*.png")) for i in range(6))
    fig = plt.figure(figsize=(7.2, 3.3)); gs = fig.add_gridspec(3, 2, width_ratios=[1.0, 1.25], hspace=0.10, wspace=0.04)
    for i_, p in enumerate(pick):
        a = fig.add_subplot(gs[i_, 0]); a.imshow(Image.open(p)); no_ticks(a)
        a.set_ylabel(["front", "front-right", "rear"][i_], fontsize=7)
        if i_ == 0: a.set_title("(a) night/rain frames: RGB | segmentation", fontsize=7.5, loc="left")
    a = fig.add_subplot(gs[:, 1]); a.set_facecolor("#222")
    im = a.imshow(ratio, extent=vext, origin="lower", cmap="RdYlGn", vmin=0, vmax=1, interpolation="nearest"); no_ticks(a); a.set_aspect("equal")
    a.set_title("(b) BEV road-vote ratio (0.2 m cells, ≥3 votes)", fontsize=7.5, loc="left"); cb = fig.colorbar(im, ax=a, fraction=0.035, pad=0.01); cb.ax.tick_params(labelsize=6)
    cb.set_label("road / (road + non-road)", fontsize=6.5)
    scalebar(a, vext[0] + 15, vext[2] + 12, 50); a.texts[-1].set_color("w"); a.lines[-1].set_color("w")
    S["seg"] = dict(model=meta["model"], images=int(nimg), cells_with_votes=int((tot > 0).sum()), road_ratio_ge_045_m2=float(((tot >= 3) & (road / np.maximum(tot, 1) >= 0.45)).sum() * vc * vc))
    save(fig, "fig5_rgb_seg")

# ---------------------------------------------------------------- Fig.6 drivable progression
import geopandas as gpd
e = json.load(open(f"{R}/s4_label/surface/bev_label.png.json")); ortho = Image.open(f"{R}/s4_label/surface/ortho_crop.png").convert("RGB")
oext = [e["x0"] - XO, e["x1"] - XO, e["y0"] - YO, e["y1"] - YO]
vers = [("v2", "(a) LiDAR connectivity only"), ("v3", "(b) + RGB road confirmation,\n    2 m width opening"), ("v4", "(c) + parked-vehicle lanes (final)")]
areas = {}
def drv(vn):
    g = gpd.read_file(f"{R}/s5_vector/kookmin_hdmap_{vn}.gpkg", layer="drivable"); g["geometry"] = g.translate(-XO, -YO); return g
fig = plt.figure(figsize=(7.2, 6.0)); gs = fig.add_gridspec(3, 3, height_ratios=[1.0, 0.85, 0.85], hspace=0.12, wspace=0.03)
zooms = [(T[np.argmin(np.abs(T[:, 0] - t0 - s)), 1:3], f"t={s} s") for s in (120, 470)]
for i_, (vn, ttl) in enumerate(vers):
    g = drv(vn); areas[vn] = float(g.area.sum())
    a = fig.add_subplot(gs[0, i_]); a.imshow(ortho, extent=oext); g.plot(ax=a, facecolor="#1a99ff", alpha=0.45, edgecolor="#0b4f8a", lw=0.25); no_ticks(a); a.set_title(ttl, fontsize=7, loc="left")
    a.set_xlim(oext[0], oext[1]); a.set_ylim(oext[2], oext[3]); a.text(0.98, 0.03, f"{areas[vn]:,.0f} m²", transform=a.transAxes, ha="right", fontsize=7, color="w", fontweight="bold")
    for r_, (zc, _) in enumerate(zooms):
        if i_ == 0: a.add_patch(Rectangle((zc[0] - 30, zc[1] - 30), 60, 60, fill=False, ec="yellow", lw=0.7)); a.text(zc[0] - 30, zc[1] + 32, ["Z1", "Z2"][r_], color="yellow", fontsize=6)
        b = fig.add_subplot(gs[1 + r_, i_]); b.imshow(ortho, extent=oext); g.plot(ax=b, facecolor="#1a99ff", alpha=0.40, edgecolor="#0b4f8a", lw=0.6)
        b.set_xlim(zc[0] - 30, zc[0] + 30); b.set_ylim(zc[1] - 30, zc[1] + 30); no_ticks(b)
        if i_ == 0: b.set_ylabel(["Z1", "Z2"][r_], fontsize=7)
S["drivable_m2"] = areas
save(fig, "fig6_drivable")

# ---------------------------------------------------------------- Fig.7 boundaries + lanelet refinement
v4 = f"{R}/s5_vector/kookmin_hdmap_v4.gpkg"; rb = gpd.read_file(v4, layer="road_boundary"); rb["geometry"] = rb.translate(-XO, -YO)
lg = f"{R}/s7_lanelet/v2026-11-20/lanelets_refined.gpkg"; LL = {p: gpd.read_file(lg, layer=p) for p in ("left", "right", "left_orig", "right_orig")}
for p in LL: LL[p]["geometry"] = LL[p].translate(-XO, -YO)
mv = []
for i_ in range(len(LL["right"])):
    a_, b_ = np.asarray(LL["right"].geometry.iloc[i_].coords), np.asarray(LL["right_orig"].geometry.iloc[i_].coords)
    if len(a_) == len(b_) and np.abs(a_ - b_).max() > 0.05: mv.append((i_, a_, b_))
kc = {"curb": "#d9480f", "obstacle": "#c2255c", "flat": "#868e96"}
fig = plt.figure(figsize=(7.2, 3.4)); gs = fig.add_gridspec(1, 3, width_ratios=[1.6, 1, 1], wspace=0.04)
a = fig.add_subplot(gs[0]); a.imshow(ortho, extent=oext, alpha=0.75)
for p, col_, lw_ in (("left_orig", "#1c7ed6", 0.5), ("right_orig", "#1c7ed6", 0.5)): LL[p].plot(ax=a, color=col_, lw=lw_)
for k_, g_ in rb.groupby("kind"): g_.plot(ax=a, color=kc.get(k_, "k"), lw=0.6)
a.set_xlim(oext[0], oext[1]); a.set_ylim(oext[2], oext[3]); no_ticks(a); a.set_title("(a) boundaries by type, Lanelet2 bounds", fontsize=7.5, loc="left")
a.legend(handles=[Line2D([], [], color=kc["curb"], lw=1.2, label="curb (height step)"), Line2D([], [], color=kc["obstacle"], lw=1.2, label="obstacle edge"),
                  Line2D([], [], color=kc["flat"], lw=1.2, label="RGB non-road edge"), Line2D([], [], color="#1c7ed6", lw=1.2, label="Lanelet2 bound")],
         loc="lower left", fontsize=5.8, frameon=True, framealpha=0.85)
for j_, (i_, a_, b_) in enumerate(mv[:2]):
    d = np.linalg.norm(a_ - b_, axis=1); k_ = int(np.argmax(d)); cx, cy = b_[k_]
    bx = fig.add_subplot(gs[1 + j_]); bx.imshow(ortho, extent=oext)
    LL["left"].plot(ax=bx, color="#1c7ed6", lw=0.8); bx.plot(b_[:, 0], b_[:, 1], color="#1c7ed6", lw=1.0, ls="--", label="right bound (original)")
    bx.plot(a_[:, 0], a_[:, 1], color="#37b24d", lw=1.4, label="right bound (refined)"); rb.plot(ax=bx, color="#d9480f", lw=1.0)
    bx.set_xlim(cx - 20, cx + 20); bx.set_ylim(cy - 20, cy + 20); no_ticks(bx); bx.set_title(f"({'bc'[j_]}) shift ≤ {d.max():.2f} m", fontsize=7.5, loc="left")
    a.add_patch(Rectangle((cx - 20, cy - 20), 40, 40, fill=False, ec="yellow", lw=0.8))
    if j_ == 0: bx.legend(loc="lower left", fontsize=5.8, framealpha=0.85)
S["boundaries"] = {k_: int((rb["kind"] == k_).sum()) for k_ in rb["kind"].unique()}; S["lanelet_moved"] = len(mv)
save(fig, "fig7_boundaries_lanelet")

# ---------------------------------------------------------------- Fig.8 HiP-AD map_infos
d = pickle.load(open(f"{R}/s8_hipad/b2d_map_infos_kookmin_v2026-11-20.pkl", "rb"))["Kookmin"]
tc = {"Center": "#495057", "Solid": "#1c7ed6", "Broken": "#74c0fc", "Curb": "#d9480f", "Marking": "#f59f00", "StopLine": "#e03131", "Crosswalk": "#ae3ec9"}
fig, ax = plt.subplots(figsize=(7.2, 3.6)); cntt = {}
for t_, P in zip(d["lane_types"], d["lane_points"]):
    cntt[t_] = cntt.get(t_, 0) + 1; P = np.asarray(P)
    ax.plot(P[:, 0], P[:, 1], color=tc.get(t_, "k"), lw=0.9 if t_ in ("Center", "Curb") else 0.6, ls="--" if t_ == "Center" else "-", rasterized=False)
ax.set_aspect("equal"); ax.set_xlabel("E − 199000 [m]"); ax.set_ylabel("N − 556000 [m]"); ax.tick_params(length=2)
ax.legend(handles=[Line2D([], [], color=tc[k_], lw=1.3, ls="--" if k_ == "Center" else "-", label=f"{k_} ({cntt[k_]})") for k_ in tc if k_ in cntt], loc="lower left", fontsize=6.5, frameon=False, ncol=2)
ax.set_title("Bench2Drive-format map (b2d_map_infos.pkl, town \"Kookmin\") used by HiP-AD")
S["hipad_map"] = cntt
save(fig, "fig8_hipad_map")

json.dump(S, open(f"{R}/paper/stats.json", "w"), indent=1, ensure_ascii=False, default=float); print(json.dumps(S, indent=1, ensure_ascii=False, default=float)[:2500])
