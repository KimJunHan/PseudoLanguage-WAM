"""신규(2026-12-01): 학위논문 발표용 nuScenes 장면별 평가 영상 — 사용자 지시("PPT 성능평가 영상은 모두 씬별 영상으로").

  nusc_video_final_20261125.py 의 사본을 고친 것(원본은 그대로).
  모델: 논문 본문 최종 = '이전 언어 최종'(MCMC 정답 미세조정 시드 0, EMA, 결정적 평가 + train 선택 splat rescore)
        결과 = results/eval_prevfinal_m0_ema_det_sel/results.pkl (planning_nusc.json L2 avg 0.4923 / 충돌 avg 0.0396 %)
  장면별 지표: results/nusc_bootstrap_20261117/persample/final_m0_sel.npz (같은 results.pkl 에서 tools/eval_nusc_planning.py 와
        같은 계산식으로 만든 표본별 시점 L2·obj_box_col; 전체 평균이 planning_nusc.json 과 일치함을 select 에서 검사)
        장면 값 = 그 장면 표본들의 1s/2s/3s 누적 평균(평가기와 같은 집계), avg = 셋의 평균.
  장면 선택 규칙(결과를 보기 전에 고정):
     대표   : 11-25 규칙 그대로 — 낮(설명에 night/rain 없음) ∧ 회전 명령 표본 ≥ 5 인 장면 중 장면 L2 avg 중앙값(len//2)
     악조건 : 설명에 night 또는 rain 이 있는 장면 중 장면 L2 avg 중앙값(len//2)
     충돌   : 장면 충돌 avg > 0 인 장면 중 장면 L2 avg 중앙값(len//2)
  형식(1920x1080): 머리띠(장면·지표·재생 배속) | 전방 3캠(예측 계획 투영) | 예측 BEV · GT BEV · 후방 3캠 · 지표·범례.
  사용 (HiP-AD_refactor 에서, CPU 만):
    python tools/visualization/nusc_video_scene_20261201.py select
    python tools/visualization/nusc_video_scene_20261201.py render --scene scene-0268
"""
import argparse, json, os, pickle, shutil, sys
import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import thesis_video_style_20261201 as S  # noqa: E402

RES = "results/eval_prevfinal_m0_ema_det_sel/results.pkl"
PLAN_JSON = "results/eval_prevfinal_m0_ema_det_sel/planning_nusc.json"
PERSAMPLE = "results/nusc_bootstrap_20261117/persample/final_m0_sel.npz"
PERSAMPLE_PRED = "results/nusc_bootstrap_20261117/preds/final_m0_sel.npz"
GT_CACHE = "results/nusc_bootstrap_20261117/gt_cache.pkl"
INFO = "data/infos/nuscenes_infos_val.pkl"
SCENE_JSON = "data/nuscenes/v1.0-trainval/scene.json"
WORK = "results/thesis_videos_20261201"
SEL = f"{WORK}/nusc_sel.pkl"
OUTDIR = "/home1/irteam/data-vol1/src/HiP-AD/docs/ppt/videos_20261201"
KEYS = ["boxes_3d", "scores_3d", "labels_3d", "trajs_3d", "trajs_score", "vectors", "scores", "labels", "plan_temp_2hz"]
CMD_KO = {0: "우회전", 1: "좌회전", 2: "직진"}
CAT_KO = {"representative": "대표(낮·회전, L2 중앙값)", "adverse": "악조건(야간·우천, L2 중앙값)",
          "collision": "충돌 발생 장면(L2 중앙값)"}
CAMS_F = ["CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT"]
CAMS_B = ["CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT"]


def cum3(a):
    a = np.asarray(a, np.float64)
    c = [a[:, :j + 1].mean() for j in range(6)]
    return dict(**{"1s": c[1], "2s": c[3], "3s": c[5]}, avg=(c[1] + c[3] + c[5]) / 3)


def cmd_select(a):
    import torch, functools
    infos = pickle.load(open(INFO, "rb"))["infos"]
    sj = json.load(open(SCENE_JSON))
    desc = {s["token"]: s["description"] for s in sj}
    name = {s["token"]: s["name"] for s in sj}
    P = np.load(PERSAMPLE)
    G = pickle.load(open(GT_CACHE, "rb"))
    assert str(np.load(PERSAMPLE_PRED)["src"]) == RES
    assert (G["scene"] == P["scene"]).all() and len(G["idx"]) == len(P["l2"])
    pj = json.load(open(PLAN_JSON))
    tot_l2, tot_c = cum3(P["l2"]), cum3(P["col"])
    assert abs(tot_l2["avg"] - pj["L2"]["avg"]) < 1e-6 and abs(tot_c["avg"] - pj["obj_box_col"]["avg"]) < 1e-9, (tot_l2, tot_c)
    row_of = {int(i): k for k, i in enumerate(G["idx"])}
    by_scene = {}
    for i, info in enumerate(infos):
        by_scene.setdefault(info["scene_token"], []).append(i)
    stat = {}
    for tok, idx in by_scene.items():
        rows = [row_of[i] for i in idx if i in row_of]
        if not rows:
            continue
        stat[tok] = dict(L2=cum3(P["l2"][rows]), col=cum3(P["col"][rows]), n_eval=len(rows), n=len(idx),
                         n_turn=sum(int(np.argmax(infos[i]["gt_ego_fut_cmd"])) != 2 for i in idx))
    def med(toks):
        r = sorted((stat[t]["L2"]["avg"], t) for t in toks)
        return r[len(r) // 2][1], len(r)
    adv = lambda t: ("night" in desc[t].lower() or "rain" in desc[t].lower())
    cats = {"representative": [t for t in stat if not adv(t) and stat[t]["n_turn"] >= 5],
            "adverse": [t for t in stat if adv(t)],
            "collision": [t for t in stat if stat[t]["col"]["avg"] > 0]}
    chosen = {}
    for c, toks in cats.items():
        t, n = med(toks)
        chosen[c] = t
        print(f"{c:15s} 후보 {n:3d} → {name[t]} L2 avg {stat[t]['L2']['avg']:.4f} col avg {100 * stat[t]['col']['avg']:.4f}% "
              f"표본 {stat[t]['n_eval']}/{stat[t]['n']} '{desc[t]}'")
    assert len(set(chosen.values())) == len(chosen), "범주 간 중복 장면"
    _tl = torch.load
    torch.load = functools.partial(_tl, map_location="cpu", weights_only=False)
    try:
        res = pickle.load(open(RES, "rb"))
    finally:
        torch.load = _tl
    assert len(res) == len(infos)
    out = dict(total=dict(L2=tot_l2, col=tot_c, n_eval=int(len(P["l2"]))), scenes={})
    for c, tok in chosen.items():
        idx = sorted(by_scene[tok], key=lambda i: infos[i]["timestamp"])
        frames = []
        for i in idx:
            r = res[i]["img_bbox"]
            k = row_of.get(i)
            frames.append(dict(idx=i, info=infos[i],
                               pred={kk: (r[kk].numpy() if hasattr(r[kk], "numpy") else r[kk]) for kk in KEYS},
                               l2=None if k is None else cum3(P["l2"][[k]])["avg"],
                               col=None if k is None else bool(P["col"][k].any())))
        out["scenes"][name[tok]] = dict(category=c, n_cand=len(cats[c]), token=tok, desc=desc[tok], stat=stat[tok], frames=frames)
    os.makedirs(WORK, exist_ok=True)
    pickle.dump(out, open(SEL, "wb"))
    print("->", SEL)


def box_bev(b):
    x, y, l, w, yaw = b[0], b[1], b[3], b[4], b[6]
    c, s = np.cos(yaw), np.sin(yaw)
    loc = np.array([[l / 2, w / 2], [l / 2, -w / 2], [-l / 2, -w / 2], [-l / 2, w / 2], [l / 2, w / 2]])
    return loc @ np.array([[c, s], [-s, c]]) + [x, y]


def in_roi(p, a):
    return bool(((np.abs(p[:, 0]) <= a.bev_x + 5) & (p[:, 1] >= a.bev_y0 - 5) & (p[:, 1] <= a.bev_y1 + 5)).any())


MAP_STYLE = {0: dict(color=S.SKY, lw=1.6, ls="-"), 1: dict(color=S.G3, lw=1.3, ls=(0, (4, 3))), 2: dict(color=S.G2, lw=1.8, ls="-")}


def bev_image(boxes, maps, trajs, ego_plan, ego_gt, a, w_px, h_px):
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(w_px / 100, h_px / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor("white")
    for lab, pts in maps:
        ax.plot(pts[:, 0], pts[:, 1], zorder=1, **MAP_STYLE[int(lab)])
    for t in trajs:
        ax.plot(t[:, 0], t[:, 1], color=S.SKY, lw=1.4, zorder=2, alpha=0.9)
        ax.plot(t[-1, 0], t[-1, 1], "o", color=S.SKY, ms=3, zorder=2)
    for b in boxes:
        c = box_bev(b)
        ax.fill(c[:, 0], c[:, 1], color=S.LSKY, zorder=3, alpha=0.8)
        ax.plot(c[:, 0], c[:, 1], color=S.BLUE, lw=1.4, zorder=3)
    ego = box_bev(np.array([0, 0, 0, 4.084, 1.85, 1.56, np.pi / 2]))
    ax.fill(ego[:, 0], ego[:, 1], color=S.NAVY, zorder=5)
    if ego_gt is not None:
        g = np.concatenate([np.zeros((1, 2)), ego_gt], 0)
        ax.plot(g[:, 0], g[:, 1], color=S.G2, lw=2.6, ls=(0, (3, 2)), zorder=6)
    if ego_plan is not None:
        p = np.concatenate([np.zeros((1, 2)), ego_plan], 0)
        ax.plot(p[:, 0], p[:, 1], color=S.NAVY, lw=3.6, zorder=7, solid_capstyle="round")
        ax.plot(p[1:, 0], p[1:, 1], "o", color=S.NAVY, mec="white", mew=1.0, ms=6, zorder=8)
    ax.set_xlim(-a.bev_x, a.bev_x); ax.set_ylim(a.bev_y0, a.bev_y1)
    ax.set_xticks([]); ax.set_yticks([])
    for s_ in ax.spines.values():
        s_.set_color(S.G4)
    for yy in (10, 20):   # 거리 눈금(전방 10·20 m)
        ax.axhline(yy, color=S.G4, lw=0.6, zorder=0)
        ax.text(-a.bev_x + 0.6, yy + 0.4, f"{yy} m", color=S.G3, fontsize=8, zorder=0)
    fig.canvas.draw()
    arr = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    from PIL import Image
    return Image.fromarray(arr)


def lidar2img(cam):
    c2l = np.eye(4); c2l[:3, :3] = np.asarray(cam["sensor2lidar_rotation"]); c2l[:3, 3] = cam["sensor2lidar_translation"]
    K = np.eye(4); K[:3, :3] = np.asarray(cam["cam_intrinsic"])
    return K @ np.linalg.inv(c2l)


def cam_tile(info, name, plan, a, w, h, crop=(0.20, 0.92)):
    from PIL import Image, ImageDraw
    cam = info["cams"][name]
    img = Image.open("data/nuscenes/samples/" + cam["data_path"].split("samples/", 1)[1]).convert("RGB")
    y0, y1 = int(900 * crop[0]), int(900 * crop[1])
    img = img.crop((0, y0, 1600, y1)).resize((w, h), Image.LANCZOS)
    d = ImageDraw.Draw(img)
    if plan is not None:
        pts = np.concatenate([np.zeros((1, 2)), plan], 0)
        dense = [pts[0]]
        for p0, p1 in zip(pts[:-1], pts[1:]):
            for t in np.linspace(0, 1, 9)[1:]:
                dense.append(p0 + (p1 - p0) * t)
        p = np.array(dense)
        homo = np.concatenate([p, np.full((len(p), 1), -1.8), np.ones((len(p), 1))], 1) @ lidar2img(cam).T
        ok = homo[:, 2] > 1.0
        uv = homo[:, :2] / np.maximum(homo[:, 2:3], 1e-3)
        sx, sy = w / 1600, h / (y1 - y0)
        uv = np.stack([uv[:, 0] * sx, (uv[:, 1] - y0) * sy], 1)
        segs = [(uv[k], uv[k + 1]) for k in range(len(p) - 1) if ok[k] and ok[k + 1]
                and all(-50 < q[0] < w + 50 and -50 < q[1] < h + 50 for q in (uv[k], uv[k + 1]))]
        for col, wd in (("#FFFFFF", 11), (S.SKY, 6)):
            for q0, q1 in segs:
                d.line([tuple(q0), tuple(q1)], fill=col, width=wd)
    d.rectangle([0, 0, d.textlength(name.replace("CAM_", ""), font=S.font(17)) + 14, 26], fill=S.NAVY)
    d.text((7, 1), name.replace("CAM_", ""), font=S.font(17), fill="white")
    return img


def short_desc(t, n=44):
    if len(t) <= n:
        return t
    cut = t[:n].rsplit(",", 1)[0]
    return cut + " …"


def cmd_render(a):
    import matplotlib
    matplotlib.use("Agg")
    from PIL import ImageDraw
    sel = pickle.load(open(SEL, "rb"))
    sc = sel["scenes"][a.scene]
    st, tot = sc["stat"], sel["total"]
    n = len(sc["frames"])
    real = n / 2.0
    fps = 2.0 if 10 <= real <= 20 else (n / 20.0 if real > 20 else n / 10.0)
    speed = fps / 2.0
    fdir = f"{WORK}/nusc_frames_{a.scene}"
    shutil.rmtree(fdir, ignore_errors=True); os.makedirs(fdir)
    t0 = sc["frames"][0]["info"]["timestamp"]
    for k, fr in enumerate(sc["frames"]):
        info, pred = fr["info"], fr["pred"]
        plan = np.asarray(pred["plan_temp_2hz"])[:6, :2]
        im = S.canvas()
        d = S.header(im, f"nuScenes val · {a.scene} · 개방 루프 평가",
                     f"{S.MODEL} 최종(MCMC SFT 시드 0, EMA) · 범주: {CAT_KO[sc['category']]} · 설명: {short_desc(sc['desc'])}",
                     f"장면 L2 {st['L2']['avg']:.3f} m · 충돌 {100 * st['col']['avg']:.2f} %",
                     f"{speed:.3g}배속 재생 · 2 Hz 키프레임 {k + 1}/{n}")
        y = S.HEADER_H + 8
        for c, nm in enumerate(CAMS_F):
            im.paste(cam_tile(info, nm, plan, a, 636, 258), (4 + c * 640, y))
        y2 = y + 258 + 8
        bh = 1080 - y2 - 8
        bw = int(bh * (2 * a.bev_x) / (a.bev_y1 - a.bev_y0))
        # 예측 BEV
        sc3 = np.asarray(pred["scores_3d"]); bx = np.asarray(pred["boxes_3d"])
        keep = sc3 >= a.box_thr
        pboxes = [b for b in bx[keep] if in_roi(b[None, :2], a)]
        tr = np.asarray(pred["trajs_3d"])[keep]; ts = np.asarray(pred["trajs_score"])[keep]
        ptraj = [np.concatenate([b[None, :2], t[np.argmax(q)][:a.motion_steps]], 0)
                 for b, t, q in zip(bx[keep], tr, ts) if in_roi(b[None, :2], a)]
        pmaps = [(l, np.asarray(v)) for v, s_, l in zip(pred["vectors"], pred["scores"], pred["labels"]) if s_ >= a.map_thr]
        gego = np.asarray(info["gt_ego_fut_trajs"]).cumsum(0)[:6, :2]
        gmask_ego = np.asarray(info["gt_ego_fut_masks"])[:6]
        gego_v = gego[: int(np.cumprod(gmask_ego == 1).sum())]
        im.paste(bev_image(pboxes, pmaps, ptraj, plan, gego_v if len(gego_v) else None, a, bw, bh - 34), (8, y2 + 34))
        m = np.asarray(info["valid_flag"])
        gb = np.asarray(info["gt_boxes"])[m]
        gfut = np.asarray(info["gt_agent_fut_trajs"])[m][:, :a.motion_steps]
        gmask = np.asarray(info["gt_agent_fut_masks"])[m][:, :a.motion_steps]
        gtraj = []
        for b, f, mk in zip(gb, gfut, gmask):
            kk = int(mk.cumprod().sum())
            if kk >= 1 and in_roi(b[None, :2], a):
                gtraj.append(np.concatenate([b[None, :2], b[:2] + f[:kk].cumsum(0)], 0))
        gmaps = [(l, np.asarray(v)) for l, vs in info["map_annos"].items() for v in vs]
        im.paste(bev_image([b for b in gb if in_roi(b[None, :2], a)], gmaps, gtraj, None,
                           gego_v if len(gego_v) else None, a, bw, bh - 34), (8 + bw + 10, y2 + 34))
        d = ImageDraw.Draw(im)
        for j, t in enumerate(["예측 BEV (검출·지도·이동·계획)", "정답 BEV (GT)"]):
            x0 = 8 + j * (bw + 10)
            d.rectangle([x0, y2, x0 + bw, y2 + 32], fill=S.BLUE)
            d.text((x0 + 10, y2 + 2), t, font=S.font(19, True), fill="white")
        cmd = CMD_KO[int(np.argmax(info["gt_ego_fut_cmd"]))]
        d.text((14, y2 + 40), f"명령: {cmd}", font=S.font(18, True), fill=S.NAVY)
        # 오른쪽: 후방 3캠 + 지표 + 범례
        xr = 8 + 2 * bw + 20
        wr = 1920 - xr - 8
        tw = (wr - 8) // 3
        th = int(tw * 648 / 1600)
        for c, nm in enumerate(CAMS_B):
            im.paste(cam_tile(info, nm, None, a, tw, th), (xr + c * (tw + 4), y2))
        yp = y2 + th + 8
        S.panel(d, [xr, yp, 1912, yp + 250], "장면 지표 (같은 results.pkl, 평가기 계산식)")
        rows = [("", "1 s", "2 s", "3 s", "평균"),
                ("L2 (m)",) + tuple(f"{st['L2'][h]:.3f}" for h in ("1s", "2s", "3s", "avg")),
                ("충돌 (%)",) + tuple(f"{100 * st['col'][h]:.2f}" for h in ("1s", "2s", "3s", "avg")),
                ("val 전체 L2",) + tuple(f"{tot['L2'][h]:.3f}" for h in ("1s", "2s", "3s", "avg"))]
        for r, row in enumerate(rows):
            for c, v in enumerate(row):
                d.text((xr + 16 + (0 if c == 0 else 150 + (c - 1) * 96), yp + 46 + r * 34), v,
                       font=S.font(20, r in (1, 2) and c == 4), fill=S.G2 if r in (0, 3) else S.NAVY)
        cur = "미래 GT 불완전 → 채점 제외" if fr["l2"] is None else \
            f"L2 {fr['l2']:.3f} m · 충돌 {'있음' if fr['col'] else '없음'}"
        d.text((xr + 16, yp + 46 + 4 * 34 + 2), f"이 키프레임: {cur}  ·  채점 표본 {st['n_eval']}/{st['n']}",
               font=S.font(19), fill=S.G1)
        yl = yp + 262
        S.panel(d, [xr, yl, 1912, 1072], "범례")
        S.legend(d, xr + 16, yl + 46, [("line", S.NAVY, "자차 예측 계획(3 s, 0.5 s 간격 점)"),
                                        ("dash", S.G2, "자차 GT 궤적(사람 주행)"),
                                        ("box", S.BLUE, "객체 상자(예측: 점수 ≥ 0.35 / GT)", S.LSKY),
                                        ("thin", S.SKY, "객체 이동 궤적(예측 최고 모드 / GT)")], size=18, row=30)
        xm = xr + wr // 2 + 40
        S.legend(d, xm, yl + 46, [("thin", S.G2, "지도: 도로 경계"), ("dash", S.G3, "지도: 차선 구분선"),
                                   ("thin", S.SKY, "지도: 횡단보도"), ("line", S.SKY, "카메라: 계획 투영")], size=18, row=30)
        S.progress(d, [xr + 16, 1040, 1896, 1050], (info["timestamp"] - t0) / 1e6 / max(real - 0.5, 0.5))
        im.save(f"{fdir}/{k:04d}.png")
    stem = f"nuscenes_final_s0_{a.scene}_{sc['category']}"
    out = f"{OUTDIR}/{stem}.mp4"
    dur = S.encode(fdir, "%04d.png", fps, out)
    pk = n // 2
    shutil.copy(f"{fdir}/{pk:04d}.png", out.replace(".mp4", "_poster.png"))
    cat_short = {"representative": "대표(중앙값)", "adverse": "악조건(중앙값)", "collision": "충돌 장면(중앙값)"}[sc["category"]]
    meta = dict(benchmark="nuScenes", scene_id=a.scene, category=sc["category"], mp4=os.path.basename(out),
                poster=os.path.basename(out).replace(".mp4", "_poster.png"), duration_s=dur,
                playback=f"{speed:.3g}x (2 Hz 키프레임 {n} 장, {fps:g} fps)",
                metrics=dict(L2_m=st["L2"], collision_pct={h: 100 * v for h, v in st["col"].items()},
                             n_eval=st["n_eval"], n_keyframes=st["n"]),
                caption_ko=f"{a.scene} · L2 {st['L2']['avg']:.2f} m · 충돌 {100 * st['col']['avg']:.2f} % · {cat_short}",
                description=sc["desc"], n_candidates=sc["n_cand"],
                source=dict(results=RES, persample=PERSAMPLE, planning_json=PLAN_JSON,
                            note="장면 값 = persample 표본별 시점 L2·충돌의 장면 내 1/2/3 s 누적 평균(평가기 집계식), 스크립트 계산"))
    json.dump(meta, open(f"{WORK}/{stem}.meta.json", "w"), indent=1, ensure_ascii=False)
    print("->", out, n, "frames", dur, "s", f"{os.path.getsize(out) / 1e6:.1f} MB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["select", "render"])
    ap.add_argument("--scene")
    ap.add_argument("--box-thr", type=float, default=0.35)
    ap.add_argument("--map-thr", type=float, default=0.4)
    ap.add_argument("--motion-steps", type=int, default=6)
    ap.add_argument("--bev-x", type=float, default=20.0)
    ap.add_argument("--bev-y0", type=float, default=-22.0)
    ap.add_argument("--bev-y1", type=float, default=30.0)
    a = ap.parse_args()
    cmd_select(a) if a.mode == "select" else cmd_render(a)
