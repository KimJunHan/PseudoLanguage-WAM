"""수정(2026-11-25): 학위논문 발표용 nuScenes 평가 시각화 영상 — 사용자 지시(데이터셋별 평가 영상, CPU 전용).

  모델: nuScenes 최종 언어 모델(MCMC 정답 미세조정 시드 0, EMA, 결정적 평가 + train 선택 splat rescore)
        결과 = results/eval_prevfinal_m0_ema_det_sel/results.pkl (planning_nusc.json L2 avg 0.4923 와 같은 평가)
  형식: 한 프레임 = [6캠 2x3 (앞줄에 예측 계획 투영)] | [예측 BEV: 박스·지도·모션·계획] | [GT BEV]
        그리는 함수는 nusc_fig_weather_qual.py 를 그대로 가져다 쓴다(같은 좌표 규약).
  장면 선택(규칙 고정, 결과를 보고 고르지 않음):
        val 장면 중 (a) 낮(설명에 night/rain 없음) (b) 회전 명령(우·좌) 표본이 5 개 이상
        (c) 미래 GT 완비 표본의 계획 L2 평균을 계산해 그 '중앙값' 장면 1 개(최선 장면이 아님).
  사용 (HiP-AD_refactor 에서, CPU 만 사용):
    python tools/visualization/nusc_video_final_20261125.py select
    python tools/visualization/nusc_video_final_20261125.py render
  출력: docs/ppt/videos_20261125/nuscenes_final_s0_<scene>.mp4 (2 Hz 키프레임, 실시간 재생)
"""
import argparse, json, os, pickle, sys, subprocess
import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "tools/visualization")
RES = "results/eval_prevfinal_m0_ema_det_sel/results.pkl"
INFO = "data/infos/nuscenes_infos_val.pkl"
SCENE_JSON = "data/nuscenes/v1.0-trainval/scene.json"
WORK = "results/thesis_videos_20261125"
SEL = f"{WORK}/nusc_video_sel.pkl"
OUTDIR = "/home1/irteam/data-vol1/src/HiP-AD/docs/ppt/videos_20261125"
FFMPEG = "/home1/irteam/data-vol1/anaconda3/envs/hipad_cpp/bin/ffmpeg"
KEYS = ["boxes_3d", "scores_3d", "labels_3d", "trajs_3d", "trajs_score", "vectors", "scores", "labels", "plan_temp_2hz"]


def plan_l2(pred, gt):
    e = np.linalg.norm(pred - gt, axis=-1)
    cum = [e[:j + 1].mean() for j in range(6)]
    return (cum[1] + cum[3] + cum[5]) / 3


def cmd_select(args):
    import torch, functools
    infos = pickle.load(open(INFO, "rb"))["infos"]
    desc = {s["token"]: s["description"] for s in json.load(open(SCENE_JSON))}
    name = {s["token"]: s["name"] for s in json.load(open(SCENE_JSON))}
    _tl = torch.load
    torch.load = functools.partial(_tl, map_location="cpu", weights_only=False)
    try:
        res = pickle.load(open(RES, "rb"))
    finally:
        torch.load = _tl
    assert len(res) == len(infos)
    by_scene = {}
    for i, info in enumerate(infos):
        by_scene.setdefault(info["scene_token"], []).append(i)
    rows = []
    for tok, idx in by_scene.items():
        d = desc[tok].lower()
        if "night" in d or "rain" in d:
            continue
        n_turn = sum(int(np.argmax(infos[i]["gt_ego_fut_cmd"])) != 2 for i in idx)
        if n_turn < 5:
            continue
        l2 = []
        for i in idx:
            if not (np.asarray(infos[i]["gt_ego_fut_masks"]) == 1).all():
                continue
            gt = np.asarray(infos[i]["gt_ego_fut_trajs"], np.float64).cumsum(0)[:6, :2]
            pred = res[i]["img_bbox"]["plan_temp_2hz"]
            pred = (pred.numpy() if hasattr(pred, "numpy") else np.asarray(pred))[:6, :2]
            l2.append(plan_l2(pred, gt))
        if l2:
            rows.append((float(np.mean(l2)), tok, len(idx), n_turn))
    rows.sort()
    med = rows[len(rows) // 2]
    print(f"후보 장면 {len(rows)} 개, 중앙값 장면 {name[med[1]]} L2 {med[0]:.3f} m, 표본 {med[2]}, 회전 {med[3]}"
          f" '{desc[med[1]]}'")
    idx = sorted(by_scene[med[1]], key=lambda i: infos[i]["timestamp"])
    out = dict(scene=name[med[1]], desc=desc[med[1]], scene_l2=med[0], n_cand=len(rows), frames=[])
    for i in idx:
        r = res[i]["img_bbox"]
        out["frames"].append(dict(idx=i, info=infos[i],
                                  pred={k: (r[k].numpy() if hasattr(r[k], "numpy") else r[k]) for k in KEYS}))
    os.makedirs(WORK, exist_ok=True)
    pickle.dump(out, open(SEL, "wb"))
    print("->", SEL)


def cmd_render(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    import nusc_fig_weather_qual as Q
    sel = pickle.load(open(SEL, "rb"))
    fdir = f"{WORK}/nusc_frames_{sel['scene']}"
    os.makedirs(fdir, exist_ok=True)
    cm = plt.get_cmap("cool")
    bw, bh = 2 * args.bev_x, args.bev_y1 - args.bev_y0
    for k, fr in enumerate(sel["frames"]):
        info, pred = fr["info"], fr["pred"]
        plan = np.asarray(pred["plan_temp_2hz"])[:6, :2]
        M, segs, (tw, th, gap) = Q.mosaic(info, plan, args)
        tot = M.shape[1] / M.shape[0] + 2 * bw / bh
        fig = plt.figure(figsize=(16, 16 / tot * 1.22))
        gs = GridSpec(1, 3, figure=fig, width_ratios=[M.shape[1] / M.shape[0], bw / bh, bw / bh], wspace=0.02,
                      left=0.005, right=0.995, top=0.80, bottom=0.01)
        ax = fig.add_subplot(gs[0, 0]); ax.imshow(M); ax.axis("off")
        for t, sg in segs:
            ax.plot(sg[:, 0], sg[:, 1], color=cm(0.15 + 0.85 * t), lw=3, solid_capstyle="round")
        for row, names in enumerate((Q.CAMS_TOP, Q.CAMS_BOT)):
            for c, nm in enumerate(names):
                ax.text(c * (tw + gap) + 6, row * (th + gap) + 6, nm.replace("CAM_", ""), color="white", fontsize=9,
                        va="top", bbox=dict(facecolor="black", alpha=0.45, pad=1, lw=0))
        cmd = Q.CMD_NAME[int(np.argmax(info["gt_ego_fut_cmd"]))]
        sc = np.asarray(pred["scores_3d"]); bx = np.asarray(pred["boxes_3d"])
        keep = sc >= args.box_thr
        pboxes = [b for b in bx[keep] if Q.in_roi(b[None, :2], args)]
        tr = np.asarray(pred["trajs_3d"])[keep]; ts = np.asarray(pred["trajs_score"])[keep]
        ptraj = [np.concatenate([b[None, :2], t[np.argmax(q)][:args.motion_steps]], 0)
                 for b, t, q in zip(bx[keep], tr, ts) if Q.in_roi(b[None, :2], args)]
        pmaps = [(l, np.asarray(v)) for v, s_, l in zip(pred["vectors"], pred["scores"], pred["labels"]) if s_ >= args.map_thr]
        ax = fig.add_subplot(gs[0, 1]); Q.draw_bev(ax, pboxes, pmaps, ptraj, plan, "", args)
        ax.set_title("Pred: box/map/motion/plan", fontsize=11, loc="left")
        ax.text(0.02, 0.01, cmd, transform=ax.transAxes, fontsize=10, va="bottom")
        m = np.asarray(info["valid_flag"])
        gb = np.asarray(info["gt_boxes"])[m]
        gfut = np.asarray(info["gt_agent_fut_trajs"])[m][:, :args.motion_steps]
        gmask = np.asarray(info["gt_agent_fut_masks"])[m][:, :args.motion_steps]
        gtraj = []
        for b, f, mk in zip(gb, gfut, gmask):
            kk = int(mk.cumprod().sum())
            if kk >= 1 and Q.in_roi(b[None, :2], args):
                gtraj.append(np.concatenate([b[None, :2], b[:2] + f[:kk].cumsum(0)], 0))
        gmaps = [(l, np.asarray(v)) for l, vs in info["map_annos"].items() for v in vs]
        gego = np.asarray(info["gt_ego_fut_trajs"]).cumsum(0)[:6, :2]
        ax = fig.add_subplot(gs[0, 2]); Q.draw_bev(ax, [b for b in gb if Q.in_roi(b[None, :2], args)], gmaps, gtraj, gego, "", args)
        ax.set_title("Ground truth", fontsize=11, loc="left")
        fig.suptitle(f"nuScenes val {sel['scene']} | PseudoLanguage-VLA final (MCMC SFT seed 0, EMA, deterministic eval) | "
                     f"frame {k + 1}/{len(sel['frames'])} (2 Hz keyframes, real time)", fontsize=12, x=0.005, ha="left", y=0.97)
        fig.savefig(f"{fdir}/{k:04d}.png", dpi=args.dpi)
        plt.close(fig)
    os.makedirs(OUTDIR, exist_ok=True)
    out = f"{OUTDIR}/nuscenes_final_s0_{sel['scene']}.mp4"
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-framerate", "2", "-i", f"{fdir}/%04d.png",
                    "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2,fps=10", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-crf", "23", "-preset", "slow", "-movflags", "+faststart", out], check=True)
    subprocess.run(["cp", f"{fdir}/0000.png", out.replace(".mp4", "_poster.png")], check=True)
    print("->", out, f"{os.path.getsize(out) / 1e6:.1f} MB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["select", "render"])
    ap.add_argument("--box-thr", type=float, default=0.35)
    ap.add_argument("--map-thr", type=float, default=0.4)
    ap.add_argument("--motion-steps", type=int, default=6)
    ap.add_argument("--bev-x", type=float, default=20.0)
    ap.add_argument("--bev-y0", type=float, default=-22.0)
    ap.add_argument("--bev-y1", type=float, default=30.0)
    ap.add_argument("--crop", type=float, nargs=2, default=[0.20, 0.92])
    ap.add_argument("--down", type=int, default=2)
    ap.add_argument("--dpi", type=int, default=110)
    a = ap.parse_args()
    cmd_select(a) if a.mode == "select" else cmd_render(a)
