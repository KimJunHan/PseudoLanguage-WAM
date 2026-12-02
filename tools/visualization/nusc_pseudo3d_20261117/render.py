# 수정(2026-11-17): 새 파일 — 표본별 "모델 3D 추정 vs 실제 센서" 그림(PNG, matplotlib).
#   행 = 변형(예: 언어 켬 = 최종 LaQ-AD, 언어 게이트 ×0, 이후 LiDAR/레이더 토큰 모델 등 --variant 로 추가),
#   열 = [BEV 패널 | CAM_FRONT_LEFT | CAM_FRONT | CAM_FRONT_RIGHT].
#   BEV: 실제 LiDAR(키프레임 + 과거 10 sweep, 회색 농도 = 높이) + 실제 레이더(5 개, 키프레임 + 과거 5 sweep,
#        자차 운동 보정 속도 화살표 1 s 길이) + GT 상자(초록, 속도 화살표) + 모델 예측 상자·속도 화살표(1 s)·예측 지도.
#   카메라: 예측 상자 투영, 색 = (예측 중심 카메라 깊이 − 그 상자 안 키프레임 LiDAR 점 깊이 중앙값).
#        LiDAR 점이 3 개 미만이면 회색 점선(LiDAR 근거 없음).
#   학생은 LiDAR/레이더를 생성하지 않는다 — 모든 센서 점은 nuScenes 원자료다.
# 사용: python render.py --variant "LaQ-AD (language on)=results/eval_prevfinal_m0_ema_det_sel/results.pkl" \
#                        --variant "language gate x0=results/pseudo3d_20261117/gate0_m0/results.pkl"
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

VCOL = ["#1f5fa8", "#d1495b", "#2a9d8f", "#8d6cab", "#e9a03b"]
MAP_COL = {0: "#6aa9e9", 1: "#e3b448", 2: "#8a8a8a"}   # ped_crossing, divider, boundary
GT_COL = "#2e9e44"
RADAR_COL = "#f08c00"
EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]


def select_samples(infos, n_per=3):
    import json
    scenes = {s["token"]: s for s in json.load(open(os.path.join(C.DATAROOT, "v1.0-trainval/scene.json")))}
    rows = []
    for i, info in enumerate(infos):
        w = C.weather_of(scenes[info["scene_token"]]["description"])
        v = np.asarray(info["valid_flag"], bool) & np.isin(info["gt_names"], C.DET_CLASSES)
        gb = np.asarray(info["gt_boxes"])
        v &= np.linalg.norm(gb[:, :2], axis=1) <= 50 if len(gb) else v
        vel = np.asarray(info["gt_velocity"])[v]
        sp = np.linalg.norm(np.nan_to_num(vel), axis=1)
        nl = np.asarray(info["num_lidar_pts"])[v]
        fast = float(sp[nl >= 10].max()) if (nl >= 10).any() else 0.0
        rows.append(dict(i=i, scene=info["scene_token"], w=w, n=int(v.sum()), fast=fast,
                         name=scenes[info["scene_token"]]["name"], desc=scenes[info["scene_token"]]["description"]))
    used, picks = set(), []

    def take(cands, key, tag):
        k = 0
        for r in sorted(cands, key=key, reverse=True):
            if r["scene"] in used:
                continue
            used.add(r["scene"]); picks.append(dict(r, tag=tag)); k += 1
            if k == n_per:
                break
    take([r for r in rows if r["w"] == "Night"], lambda r: r["n"], "night")
    take([r for r in rows if r["w"] == "Rain"], lambda r: r["n"], "rain")
    take([r for r in rows if r["w"] == "Day"], lambda r: r["n"], "crowded (day)")
    take([r for r in rows], lambda r: r["fast"], "fast object")
    return picks


def draw_bev(ax, lid, rad, info, pred, color, args, title):
    m = (np.abs(lid[:, 0]) < args.bev) & (lid[:, 1] > -args.bev_back) & (lid[:, 1] < args.bev)
    z = np.clip(lid[m, 2], -2.5, 1.5)
    ax.scatter(lid[m, 0], lid[m, 1], c=z, cmap="Greys", vmin=-4.0, vmax=1.5, s=0.05, lw=0, rasterized=True, zorder=1)
    if pred is not None:
        for lab, pts, sc in pred["maps"]:
            if sc >= args.map_thr:
                ax.plot(pts[:, 0], pts[:, 1], color=MAP_COL.get(lab, "#999"), lw=1.0, alpha=0.9, zorder=2)
    # 레이더: 점 + 보정 속도 화살표(1 s)
    ax.scatter(rad["xy"][:, 0], rad["xy"][:, 1], s=np.where(rad["key"], 7, 3), c=RADAR_COL, lw=0, zorder=4,
               alpha=np.where(rad["key"], 1.0, 0.5))
    sp = np.linalg.norm(rad["v"], axis=1)
    mv = sp >= 0.5
    if mv.any():
        ax.quiver(rad["xy"][mv, 0], rad["xy"][mv, 1], rad["v"][mv, 0], rad["v"][mv, 1], angles="xy", scale_units="xy",
                  scale=1.0, color=RADAR_COL, width=0.0025, headwidth=3, zorder=4)
    # GT
    vf = np.asarray(info["valid_flag"], bool) & np.isin(info["gt_names"], C.DET_CLASSES)
    for b, v in zip(np.asarray(info["gt_boxes"])[vf], np.asarray(info["gt_velocity"])[vf]):
        c = C.box_corners_bev(b)
        ax.plot(c[:, 0], c[:, 1], color=GT_COL, lw=1.1, zorder=5)
        if np.isfinite(v).all() and np.linalg.norm(v) >= 0.5:
            ax.annotate("", xy=(b[0] + v[0], b[1] + v[1]), xytext=(b[0], b[1]),
                        arrowprops=dict(arrowstyle="-|>", color=GT_COL, lw=0.9, mutation_scale=6), zorder=5)
    # 예측
    if pred is not None:
        k = pred["scores"] >= args.box_thr
        for b in pred["boxes"][k]:
            c = C.box_corners_bev(b)
            ax.plot(c[:, 0], c[:, 1], color=color, lw=1.1, ls="-", zorder=6)
            ax.plot([b[0], (c[0, 0] + c[1, 0]) / 2], [b[1], (c[0, 1] + c[1, 1]) / 2], color=color, lw=0.8, zorder=6)
            if np.linalg.norm(b[7:9]) >= 0.5:
                ax.annotate("", xy=(b[0] + b[7], b[1] + b[8]), xytext=(b[0], b[1]),
                            arrowprops=dict(arrowstyle="-|>", color=color, lw=1.0, mutation_scale=7), zorder=7)
    ego = C.box_corners_bev(np.array([0, 0, 0, 4.084, 1.85, 1.56, np.pi / 2]))
    ax.fill(ego[:, 0], ego[:, 1], color="#222", zorder=8)
    ax.set_xlim(-args.bev, args.bev); ax.set_ylim(-args.bev_back, args.bev); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, fontsize=8, loc="left", pad=2)
    ax.text(0.99, 0.01, f"{2 * args.bev:.0f} m wide", transform=ax.transAxes, fontsize=6, ha="right", va="bottom", color="#555")


def draw_cam(ax, info, cam_name, lid_kf, pred, args, cmap, norm):
    from PIL import Image
    cam = info["cams"][cam_name]
    img = Image.open(C.cam_image_path(cam)).convert("RGB")
    W, H = img.size
    ax.imshow(img); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(cam_name, fontsize=7, loc="left", pad=2)
    T, K = C.lidar2cam(cam)
    deltas = []
    if pred is None:
        return deltas
    pc = (T[:3, :3] @ lid_kf[:, :3].T + T[:3, 3:4]).T
    k = pred["scores"] >= args.box_thr
    for b in pred["boxes"][k]:
        cor = C.box_corners_3d(b)
        cc = (T[:3, :3] @ cor.T + T[:3, 3:4]).T
        ctr = T[:3, :3] @ b[:3] + T[:3, 3]
        if (cc[:, 2] < 0.5).any() or ctr[2] < 1.0:
            continue
        uv = (K @ cc.T).T
        uv = uv[:, :2] / uv[:, 2:3]
        cu = K @ ctr
        cu = cu[:2] / cu[2]
        if not (0 <= cu[0] < W and 0 <= cu[1] < H):
            continue
        m = C.points_in_box(lid_kf[:, :3], b, margin=0.2)
        m &= pc[:, 2] > 0.5
        if m.sum() >= 3:
            dl = float(np.median(pc[m, 2]))
            d = ctr[2] - dl
            deltas.append(d)
            col, ls, lw = cmap(norm(d)), "-", 1.4
            lab = f"{ctr[2]:.1f}/{dl:.1f}"
        else:
            col, ls, lw, lab = "#bdbdbd", "--", 0.9, f"{ctr[2]:.1f}/–"
        for a, bb in EDGES:
            ax.plot(uv[[a, bb], 0], uv[[a, bb], 1], color=col, lw=lw, ls=ls)
        if args.labels:
            ax.text(uv[:, 0].min(), uv[:, 1].min() - 4, lab, fontsize=4.5, color="white",
                    bbox=dict(boxstyle="square,pad=0.1", fc=(0, 0, 0, 0.55), ec="none"), clip_on=True)
    return deltas


def render_sample(nusc, infos, pick, variants, args, outdir):
    info = infos[pick["i"]]
    lid = C.load_lidar_multisweep(nusc, info, nsweeps=11)
    lid_kf = C.load_lidar_keyframe(info)
    rad = C.load_radar(nusc, info, nsweeps=6)
    nv = len(variants)
    # 배치: 위 = 변형별 BEV 를 나란히, 아래 = 변형마다 앞 카메라 3 장 한 줄.
    W = 18.0
    bev_w = min(6.5, (W - 2.5) / nv)
    bev_h = bev_w * (args.bev + args.bev_back) / (2 * args.bev)
    cam_h = (W * 0.9 / 3) * 900 / 1600 + 0.25
    H = 0.75 + bev_h + 0.3 + nv * cam_h + 0.6
    fig = plt.figure(figsize=(W, H))
    cmap = plt.get_cmap("coolwarm"); norm = matplotlib.colors.Normalize(-args.dmax, args.dmax)
    stats = []
    top = 1 - 0.75 / H
    gtop = fig.add_gridspec(1, nv, left=0.01, right=0.01 + nv * bev_w / W, top=top, bottom=top - bev_h / H, wspace=0.02)
    cb0 = top - (bev_h + 0.3) / H
    gcam = fig.add_gridspec(nv, 3, left=0.01, right=0.91, top=cb0, bottom=0.6 / H, wspace=0.02, hspace=0.12)
    for r, (vn, res) in enumerate(variants):
        pred = res[pick["i"]]
        ax = fig.add_subplot(gtop[0, r])
        npred = int((pred["scores"] >= args.box_thr).sum())
        draw_bev(ax, lid, rad, info, pred, VCOL[r % 5], args, f"BEV — {vn}  ({npred} boxes, score ≥{args.box_thr})")
        allD = []
        for c, cn in enumerate(C.FRONT_CAMS):
            axc = fig.add_subplot(gcam[r, c])
            allD += draw_cam(axc, info, cn, lid_kf, pred, args, cmap, norm)
            if c == 0:
                axc.set_title(f"{cn}   [{vn}]", fontsize=7, loc="left", pad=2, color=VCOL[r % 5])
        if allD:
            stats.append(f"{vn}: median(pred−LiDAR depth) {np.median(allD):+.2f} m over {len(allD)} boxes")
    hand = [Line2D([], [], color=GT_COL, lw=1.2, label="GT box / GT velocity (arrow = 1 s)"),
            Line2D([], [], marker="o", ls="", color=RADAR_COL, ms=3, label="real radar pts (5 radars, 6 sweeps) + ego-compensated velocity (1 s)"),
            Line2D([], [], marker="s", ls="", color="#777", ms=3, label="real LiDAR, keyframe + 10 sweeps (darker = higher)")] + \
           [Line2D([], [], color=VCOL[k % 5], lw=1.2, label=f"model 3D estimate: {n} (box, velocity 1 s, map)") for k, (n, _) in enumerate(variants)]
    fig.legend(handles=hand, fontsize=7, loc="upper left", bbox_to_anchor=(0.02 + nv * bev_w / W, top), frameon=False)
    cax = fig.add_axes([0.925, 0.6 / H + 0.02, 0.008, cb0 - 0.6 / H - 0.04])
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    cb.set_label("camera depth: predicted box centre − median LiDAR depth inside box (m)\n"
                 "(+ ≈ half the object depth is expected: LiDAR hits the visible surface)\n"
                 "box label = predicted / LiDAR depth (m); grey dashed = <3 LiDAR points in box", fontsize=6)
    cb.ax.tick_params(labelsize=6)
    fig.suptitle(f"[{pick['tag']}] {pick['name']} — {pick['desc'][:90]}   |   sample {info['token'][:8]}, "
                 f"{pick['n']} GT ≤50 m   |   " + " ; ".join(stats), fontsize=7.5, x=0.01, y=1 - 0.2 / H, ha="left", va="top")
    fn = os.path.join(outdir, f"sample_{pick['order']:02d}_{pick['tag'].split()[0]}_{info['token'][:8]}.png")
    fig.savefig(fn, dpi=args.dpi)
    plt.close(fig)
    print("saved", fn, flush=True)
    return fn


def render_overlay(nusc, infos, picks, variants, args, outdir):
    """논문·PPT 후보: 4 표본 BEV 에 변형 예측을 겹쳐 그림(언어가 무엇을 바꾸는지)."""
    sel = []
    for tag in ("night", "rain", "crowded", "fast"):
        sel += [p for p in picks if p["tag"].startswith(tag)][:1]
    fig, axs = plt.subplots(1, len(sel), figsize=(4.2 * len(sel), 4.9))
    for ax, p in zip(np.atleast_1d(axs), sel):
        info = infos[p["i"]]
        lid = C.load_lidar_multisweep(nusc, info, nsweeps=11)
        rad = C.load_radar(nusc, info, nsweeps=6)
        draw_bev(ax, lid, rad, info, None, None, args, f"{p['tag']}: {p['name']}")
        for k, (vn, res) in enumerate(variants):
            pred = dict(res[p["i"]]); pred["maps"] = []
            kk = pred["scores"] >= args.box_thr
            for b in pred["boxes"][kk]:
                c = C.box_corners_bev(b)
                ax.plot(c[:, 0], c[:, 1], color=VCOL[k % 5], lw=1.0, ls="-" if k == 0 else (0, (3, 1.5)), zorder=6 + k)
                if np.linalg.norm(b[7:9]) >= 0.5:
                    ax.annotate("", xy=(b[0] + b[7], b[1] + b[8]), xytext=(b[0], b[1]),
                                arrowprops=dict(arrowstyle="-|>", color=VCOL[k % 5], lw=0.9, mutation_scale=6), zorder=7 + k)
    hand = [Line2D([], [], color=GT_COL, lw=1.2, label="GT box / velocity (1 s)"),
            Line2D([], [], marker="o", ls="", color=RADAR_COL, ms=3, label="real radar + compensated velocity (1 s)"),
            Line2D([], [], marker="s", ls="", color="#777", ms=3, label="real LiDAR (11 sweeps, shade = height)")] + \
           [Line2D([], [], color=VCOL[k % 5], lw=1.2, ls="-" if k == 0 else (0, (3, 1.5)), label=f"model 3D estimate: {n}")
            for k, (n, _) in enumerate(variants)]
    fig.legend(handles=hand, loc="lower center", ncol=len(hand), fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fn = os.path.join(outdir, "overlay_bev_4samples.png")
    fig.savefig(fn, dpi=args.dpi); fig.savefig(fn.replace(".png", ".pdf"))
    plt.close(fig)
    print("saved", fn)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", action="append", required=True, help="이름=results.pkl (행 순서대로)")
    ap.add_argument("--out", default=os.path.join(C.ROOT, "docs/figures/pseudo3d_20261117"))
    ap.add_argument("--box_thr", type=float, default=0.3)
    ap.add_argument("--map_thr", type=float, default=0.4)
    ap.add_argument("--bev", type=float, default=40.0)
    ap.add_argument("--bev_back", type=float, default=25.0)
    ap.add_argument("--dmax", type=float, default=4.0)
    ap.add_argument("--dpi", type=int, default=170)
    ap.add_argument("--labels", type=int, default=1)
    ap.add_argument("--only", type=int, nargs="*", default=None, help="고른 12 표본 중 순번만")
    args = ap.parse_args()
    from nuscenes.nuscenes import NuScenes
    infos = C.load_infos()
    picks = select_samples(infos)
    for k, p in enumerate(picks):
        p["order"] = k
    with open(os.path.join(args.out, "samples.tsv"), "w") as f:
        f.write("order\ttag\tsample_index\tsample_token\tscene\tn_gt_50m\tmax_gt_speed\tdescription\n")
        for p in picks:
            f.write(f"{p['order']}\t{p['tag']}\t{p['i']}\t{infos[p['i']]['token']}\t{p['name']}\t{p['n']}\t{p['fast']:.2f}\t{p['desc']}\n")
    variants = []
    for v in args.variant:
        n, path = v.split("=", 1)
        print("load", n, path, flush=True)
        variants.append((n, C.load_results(path)))
    nusc = NuScenes(version="v1.0-trainval", dataroot=C.DATAROOT, verbose=False)
    os.makedirs(args.out, exist_ok=True)
    for p in picks:
        if args.only is None or p["order"] in args.only:
            render_sample(nusc, infos, p, variants, args, args.out)
    render_overlay(nusc, infos, picks, variants, args, args.out)


if __name__ == "__main__":
    main()
