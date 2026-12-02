# 신규(2026-12-01): 학위논문 발표용 NAVSIM navtest 장면별 평가 영상 — 사용자 지시("PPT 성능평가 영상은 모두 씬별 영상으로").
#   navsim_video_switch_20261125.py(여러 장면 몽타주 1 개)의 사본을 고쳐 장면(token) 하나 = 영상 하나로 만든다(원본은 그대로).
#   장면 = 11-25 덱 NAVSIM 정성 슬라이드 (a)–(d) 와 같은 token 4 개(docs/iv/figures/navsim_qual_switch.json, 규칙 고정:
#     교체 판정기 이득 = token EPDMS(교체 후) − (교체 전), 공식 CSV; 이득 상위 3(동률 token 오름차순, 로그당 1) + 하위 1, 시드 0).
#   한 영상 = 그 token 의 NAVSIM 장면(과거 3 + 결정 시점 + 미래 8 프레임, 2 Hz, 결정 시점 좌표계 고정) BEV + 전방 카메라(CAM_F0).
#     과거·결정 시점: 자차·주변 = 로그. 미래: 주변 = 로그 재생(비반응 평가와 같은 가정), 자차 상자 = 최종 계획 포즈(채점용
#     LQR 시뮬레이션이 아님), 교체 전 계획 포즈(회색 윤곽)·사람 주행 포즈(하늘색 점선 윤곽)를 함께 그린다.
#   지표 = token 의 EPDMS 하위 점수, 공식 CSV(교체 전 full_s0_safetyfilter_ec / 최종 full_s0_safetyfilter_ec_switch) 값 그대로.
#   후보 16 개 = results/navsim_safety_filter_apply_20261117/navtest_s0_dump/modes.npz, 최종·교체 전 선택이 navsim_pred.pkl 과
#   같은지 검사(어긋나면 중단). 학습·채점은 하지 않는다. CPU 만.
# 사용(navsim env: source scripts/navsim/navsim_env.sh):
#   python tools/visualization/navsim_video_scene_20261201.py --example 0
import argparse
import glob
import json
import os
import pickle
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import thesis_video_style_20261201 as S  # noqa: E402

COLS = ["no_at_fault_collisions", "drivable_area_compliance", "driving_direction_compliance", "traffic_light_compliance",
        "ego_progress", "time_to_collision_within_bound", "lane_keeping", "history_comfort", "two_frame_extended_comfort", "score"]
SHORT = ["NC", "DAC", "DDC", "TLC", "EP", "TTC", "LK", "HC", "EC", "EPDMS"]
KO = ["과실 충돌 없음", "주행 가능 영역", "주행 방향", "신호 준수", "진행도", "충돌 여유 시간", "차로 유지", "승차감(이력)",
      "승차감(연장)", "종합"]
EV = "evaluation/grpo_navsim_safe_20261116"
SEED = 0
SEL_JSON = "/home1/irteam/data-vol1/src/HiP-AD/docs/iv/figures/navsim_qual_switch.json"
DUMP = "results/navsim_safety_filter_apply_20261117/navtest_s0_dump/modes.npz"
WORK = "results/thesis_videos_20261201"
OUTDIR = "/home1/irteam/data-vol1/src/HiP-AD/docs/ppt/videos_20261201"
NH, NPLAN = 4, 8


def csv_of(d):
    fs = sorted(glob.glob(os.path.join(d, "epdms", "*.csv")))
    assert len(fs) == 1, d
    df = pd.read_csv(fs[0])
    return df[df["token"] != "average_all_frames"].set_index("token"), fs[0]


def fmt(v):
    v = float(v)
    return "–" if np.isnan(v) else (f"{int(v)}" if v in (0.0, 1.0) else f"{v:.3f}")


def to_local(xyh, origin):
    """전역 (x,y,h) → origin(전역 x,y,h) 기준 지역 좌표."""
    c, s = np.cos(origin[2]), np.sin(origin[2])
    dx, dy = xyh[..., 0] - origin[0], xyh[..., 1] - origin[1]
    return np.stack([c * dx + s * dy, -s * dx + c * dy, xyh[..., 2] - origin[2]], -1)


def to_global(xyh, pose):
    c, s = np.cos(pose[2]), np.sin(pose[2])
    return np.stack([pose[0] + c * xyh[..., 0] - s * xyh[..., 1], pose[1] + s * xyh[..., 0] + c * xyh[..., 1],
                     xyh[..., 2] + pose[2]], -1)


def corners(x, y, h, l, w):
    c, s = np.cos(h), np.sin(h)
    loc = np.array([[l / 2, w / 2], [l / 2, -w / 2], [-l / 2, -w / 2], [-l / 2, w / 2], [l / 2, w / 2]])
    return loc @ np.array([[c, s], [-s, c]]) + [x, y]


def ego_corners(pose):
    """pacifica 차체(뒤차축 기준 pose) 꼭짓점(지역 좌표)."""
    from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
    vp = get_pacifica_parameters()
    off = vp.rear_axle_to_center
    x, y, h = pose
    return corners(x + off * np.cos(h), y + off * np.sin(h), h, vp.length, vp.width)


def style_navsim_map():
    from navsim.visualization import config as C
    from nuplan.common.maps.abstract_map import SemanticMapLayer as L
    pal = {L.LANE: ("#E6EAF0", 1.0, "#E6EAF0", 0.0), L.WALKWAYS: ("#F2F4F7", 1.0, "#F2F4F7", 0.0),
           L.CARPARK_AREA: ("#EEF1F5", 1.0, "#EEF1F5", 0.0), L.INTERSECTION: (S.LSKY, 0.9, S.LSKY, 0.0),
           L.STOP_LINE: ("#FFFFFF", 0.0, "#FFFFFF", 0.0), L.CROSSWALK: (S.G4, 0.6, S.G3, 0.8)}
    for k, (fc, fa, lc, la) in pal.items():
        C.MAP_LAYER_CONFIG[k].update(fill_color=fc, fill_color_alpha=fa, line_color=lc, line_color_alpha=la)
    C.MAP_LAYER_CONFIG[L.BASELINE_PATHS].update(line_color=S.G4, line_color_alpha=1.0)
    C.BEV_PLOT_CONFIG["background_color"] = "#FFFFFF"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--example", type=int, required=True)
    a = ap.parse_args()
    old_d, new_d = f"{EV}/full_s{SEED}_safetyfilter_ec", f"{EV}/full_s{SEED}_safetyfilter_ec_switch"
    (old, old_csv), (new, new_csv) = csv_of(old_d), csv_of(new_d)
    sel = json.load(open(SEL_JSON))
    assert sel["seed"] == SEED
    ex = sel["examples"][a.example]
    tok = ex["token"]
    pk = np.load(os.path.join(new_d, "picks.npz"))
    q = {t: i for i, t in enumerate(pk["tokens"].astype(str))}[tok]
    m = np.load(DUMP)
    poses = m["poses16"][{t: i for i, t in enumerate(m["tokens"].astype(str))}[tok]]
    i_new, i_old = int(pk["new"][q]), int(pk["ec"][q])
    pred_new = pickle.load(open(os.path.join(new_d, "navsim_pred.pkl"), "rb"))
    pred_old = pickle.load(open(os.path.join(old_d, "navsim_pred.pkl"), "rb"))
    assert np.allclose(pred_new[tok], poses[i_new], atol=1e-5) and np.allclose(pred_old[tok], poses[i_old], atol=1e-5), tok

    from navsim.common.dataclasses import SceneFilter, SensorConfig
    from navsim.common.dataloader import SceneLoader
    from navsim.visualization.bev import add_map_to_bev_ax
    from nuplan.common.actor_state.state_representation import StateSE2
    style_navsim_map()
    root = Path(os.environ["OPENSCENE_DATA_ROOT"])
    sc_cfg = SensorConfig(cam_f0=True, cam_l0=False, cam_l1=False, cam_l2=False, cam_r0=False, cam_r1=False, cam_r2=False,
                          cam_b0=False, lidar_pc=False)
    loader = SceneLoader(data_path=root / "navsim_logs" / "test", original_sensor_path=root / "sensor_blobs" / "test",
                         scene_filter=SceneFilter(num_history_frames=NH, num_future_frames=10, frame_interval=1, has_route=True,
                                                  log_names=[ex["log"]], tokens=[tok]), sensor_config=sc_cfg)
    scene = loader.get_scene_from_token(tok)
    fr = scene.frames
    O = np.asarray(fr[NH - 1].ego_status.ego_pose, np.float64)
    human = scene.get_future_trajectory(NPLAN).poses
    nfr = NH + NPLAN
    ego_log = [to_local(np.asarray(fr[i].ego_status.ego_pose, np.float64), O) for i in range(nfr)]
    L = max(12.0, float(poses[:, :, 0].max()) + 6.0, float(human[:, 0].max()) + 6.0)  # 보기 창: 전진 최대 + 6 m, 최소 12 m
    o_row, n_row = old.loc[tok, COLS], new.loc[tok, COLS]
    switched = i_new != i_old
    kind_ko = "교체 판정기 이득" if ex["kind"] == "gain" else "교체 판정기 손실"
    lab = f"({chr(97 + a.example)})"
    fdir = f"{WORK}/navsim_frames_{tok}"
    shutil.rmtree(fdir, ignore_errors=True); os.makedirs(fdir)
    k_out = 0
    HOLD_DEC = 6   # 결정 시점 3 s 정지(2 fps × 6)
    for i in range(nfr):
        fig = plt.figure(figsize=(9.4, 9.4), dpi=100)
        ax = fig.add_axes([0, 0, 1, 1])
        add_map_to_bev_ax(ax, scene.map_api, StateSE2(*O))
        ann = fr[i].annotations
        pi = np.asarray(fr[i].ego_status.ego_pose, np.float64)
        for nm, b in zip(ann.names, ann.boxes):
            g = to_local(to_global(np.array([b[0], b[1], b[6]]), pi), O)
            c = corners(g[0], g[1], g[2], b[3], b[4])
            veh = nm in ("vehicle", "bicycle")
            ax.fill(c[:, 1], c[:, 0], color=S.LSKY if veh else S.G5, zorder=10)
            ax.plot(c[:, 1], c[:, 0], color=S.BLUE if veh else (S.SKY if nm == "pedestrian" else S.G3), lw=1.4, zorder=11)
        for cnd in range(16):
            ax.plot(poses[cnd, :, 1], poses[cnd, :, 0], color=S.G4, lw=1.0, zorder=20)
        ax.plot(human[:, 1], human[:, 0], color=S.SKY, lw=2.4, ls=(0, (3, 2)), zorder=26)
        if switched:
            ax.plot(poses[i_old, :, 1], poses[i_old, :, 0], color=S.G2, lw=3.0, zorder=23)
        ax.plot(poses[i_new, :, 1], poses[i_new, :, 0], color=S.NAVY, lw=3.4, zorder=24)
        ax.plot(poses[i_new, :, 1], poses[i_new, :, 0], "o", color=S.NAVY, mec="white", ms=5, zorder=25)
        if i < NH:
            e = ego_corners(ego_log[i])
            ax.fill(e[:, 1], e[:, 0], color=S.NAVY, alpha=0.55, zorder=22)
        else:
            j = i - NH
            e = ego_corners(human[j]); ax.plot(e[:, 1], e[:, 0], color=S.SKY, lw=2.2, ls=(0, (3, 2)), zorder=29)
            if switched:
                e = ego_corners(poses[i_old, j]); ax.plot(e[:, 1], e[:, 0], color=S.G2, lw=2.2, zorder=29)
            e = ego_corners(poses[i_new, j]); ax.fill(e[:, 1], e[:, 0], color=S.NAVY, alpha=0.55, zorder=22); ax.plot(e[:, 1], e[:, 0], color=S.NAVY, lw=2.0, zorder=22)
        ax.set_xlim(0.6 * L, -0.6 * L); ax.set_ylim(-0.25 * L, L * 0.95)
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xticks([]); ax.set_yticks([])
        for s_ in ax.spines.values():
            s_.set_color(S.G4)
        fig.canvas.draw()
        bev = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        plt.close(fig)

        im = S.canvas()
        t = (i - (NH - 1)) * 0.5
        phase = "과거(로그)" if t < 0 else ("결정 시점" if t == 0 else "미래: 자차 = 계획 포즈 · 주변 = 로그 재생")
        d = S.header(im, f"NAVSIM navtest · {lab} token {tok} · {kind_ko}",
                     f"{S.MODEL} 최종(안전 GRPO s0 + 안전 필터 + 승차감 + 교체 판정기) · 로그 {ex['log']}",
                     f"EPDMS {fmt(o_row['score'])} → {fmt(n_row['score'])}",
                     "0.5배속 재생(2 Hz 프레임 1 s 씩) · 결정 시점 3 s 정지")
        y0 = S.HEADER_H + 10
        bev = S.fit(bev, 940, 1080 - y0 - 10)
        im.paste(bev, (10, y0))
        d = ImageDraw.Draw(im)
        d.rectangle([10, y0, 10 + 470, y0 + 40], fill=S.NAVY)
        d.text((22, y0 + 4), f"t = {t:+.1f} s · {phase}", font=S.font(20, True), fill="white")
        img = fr[i].cameras.cam_f0.image
        cam = S.fit(Image.fromarray(img), 940, 529, bg=S.G5) if img is not None else Image.new("RGB", (940, 529), S.G5)
        im.paste(cam, (970, y0))
        d.rectangle([970, y0, 970 + 300, y0 + 32], fill=S.NAVY)
        d.text((980, y0 + 2), "전방 카메라 CAM_F0 (로그 영상)", font=S.font(17), fill="white")
        yp = y0 + 529 + 10
        S.panel(d, [970, yp, 1450, 1070], "token 하위 점수 (공식 CSV)")
        d.text((990, yp + 44), "지표", font=S.font(17), fill=S.G2)
        d.text((1250, yp + 44), "교체 전 → 최종", font=S.font(17), fill=S.G2)
        for r, (sn, ko, c) in enumerate(zip(SHORT, KO, COLS)):
            ov, nv = float(o_row[c]), float(n_row[c])
            same = (np.isnan(ov) and np.isnan(nv)) or abs(ov - nv) < 1e-9
            yy = yp + 70 + r * 30
            if not same:
                d.rectangle([980, yy - 1, 1440, yy + 27], fill=S.LSKY)
            d.text((990, yy), sn, font=S.font(18, True), fill=S.NAVY)
            d.text((1068, yy + 1), ko, font=S.font(16), fill=S.G2)
            d.text((1250, yy), f"{fmt(ov)}  →  {fmt(nv)}", font=S.font(18, not same), fill=S.NAVY if not same else S.G1)
        S.panel(d, [1460, yp, 1910, 1070], "범례")
        items = [("line", S.NAVY, "최종 계획(교체 후)"), ("box", S.NAVY, "자차(미래 = 최종 계획 포즈)", "#6D82A0"), ("line", S.G2, "교체 전 계획(필터+승차감)"),
                 ("thin", S.G4, "후보 궤적 16 개"), ("dash", S.SKY, "사람 주행(로그)"),
                 ("box", S.BLUE, "주변 차량(로그)", S.LSKY), ("box", S.SKY, "보행자(로그)", S.G5),
                 ("box", S.LSKY, "교차로 영역(지도)", S.LSKY)]
        if not switched:
            items.pop(1)
        S.legend(d, 1476, yp + 48, items, size=17, row=30)
        d.text((1476, 1036), "강조 행 = 교체로 바뀐 하위 점수" if switched else "교체 없음(같은 궤적)", font=S.font(16), fill=S.G2)
        S.progress(d, [970 + 310, y0 + 12, 1900, y0 + 22], i / (nfr - 1))
        im.save(f"{fdir}/f{i:02d}.png")
        for _ in range(HOLD_DEC if i == NH - 1 else 2):
            os.symlink(f"f{i:02d}.png", f"{fdir}/{k_out:04d}.png")
            k_out += 1
    stem = f"navsim_navtest_final_s0_{lab[1]}_{tok}_{ex['kind']}"
    out = f"{OUTDIR}/{stem}.mp4"
    dur = S.encode(fdir, "%04d.png", 2, out)
    shutil.copy(f"{fdir}/f{NH - 1:02d}.png", out.replace(".mp4", "_poster.png"))
    metrics = {s: dict(before=None if np.isnan(float(o_row[c])) else float(o_row[c]),
                       final=None if np.isnan(float(n_row[c])) else float(n_row[c])) for s, c in zip(SHORT, COLS)}
    meta = dict(benchmark="NAVSIM", scene_id=f"navtest token {tok} (log {ex['log']})", category=ex["kind"],
                rule=sel["rule"], mp4=os.path.basename(out), poster=os.path.basename(out).replace(".mp4", "_poster.png"),
                duration_s=dur, playback="0.5x (2 Hz 로그 프레임 각 1 s, 결정 시점 3 s 정지), 12 프레임 = −1.5 s…+4.0 s",
                metrics=metrics, switched=bool(switched),
                caption_ko=f"{lab} token {tok[:8]} · EPDMS {fmt(o_row['score'])}→{fmt(n_row['score'])} · {kind_ko}",
                source=dict(before_csv=old_csv, final_csv=new_csv, dump=DUMP, picks=os.path.join(new_d, "picks.npz"),
                            selection_json=SEL_JSON))
    json.dump(meta, open(f"{WORK}/{stem}.meta.json", "w"), indent=1, ensure_ascii=False)
    print("->", out, k_out, "frames", dur, "s", f"{os.path.getsize(out) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
