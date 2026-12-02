# 신규(2026-11-25): 학위논문 발표용 NAVSIM navtest 평가 시각화 영상 — 사용자 지시(데이터셋별 평가 영상, CPU 전용).
#   tools/navsim/vis_switch_qual.py(정적 그림 navsim_qual_switch)의 그리기·정합 검사를 그대로 쓰고, 같은 규칙으로 고른
#   예시 token(성공 3 + 실패 1, docs/iv/figures/navsim_qual_switch.json) 각각의 앞뒤로 같은 로그의 연속 평가 프레임
#   (0.5 s 간격이 끊기지 않는 구간, 최대 ±W 프레임)을 BEV 로 그려 2 Hz 실시간으로 잇는다. 학습·채점은 하지 않는다.
#   최종 모델 = 안전 가중 GRPO full_s0 + 안전 필터 + 승차감 일관성 + 교체 판정기
#     (evaluation/grpo_navsim_safe_20261116/full_s0_safetyfilter_ec_switch), 교체 전 = full_s0_safetyfilter_ec.
#   프레임마다 표시하는 token EPDMS·하위 점수는 공식 CSV 값 그대로다.
# 사용(navsim env, 환경변수는 scripts/navsim 과 같게):
#   python tools/visualization/navsim_video_switch_20261125.py
import glob
import json
import os
import pickle
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

COLS = ["no_at_fault_collisions", "drivable_area_compliance", "driving_direction_compliance", "traffic_light_compliance",
        "ego_progress", "time_to_collision_within_bound", "lane_keeping", "history_comfort", "two_frame_extended_comfort", "score"]
SHORT = ["NC", "DAC", "DDC", "TLC", "EP", "TTC", "LK", "HC", "EC", "EPDMS"]
EV = "evaluation/grpo_navsim_safe_20261116"
SEED = 0
W = 8
SEL_JSON = "/home1/irteam/data-vol1/src/HiP-AD/docs/iv/figures/navsim_qual_switch.json"
INFOS = "data/infos/navsim_20261019/navsim_navtest.pkl"
DUMP = "results/navsim_safety_filter_apply_20261117/navtest_s0_dump/modes.npz"
WORK = "results/thesis_videos_20261125/navsim_frames"
OUT = "/home1/irteam/data-vol1/src/HiP-AD/docs/ppt/videos_20261125/navsim_navtest_final_s0_switch.mp4"
FFMPEG = "/home1/irteam/data-vol1/anaconda3/envs/hipad_cpp/bin/ffmpeg"


def csv_of(d):
    fs = sorted(glob.glob(os.path.join(d, "epdms", "*.csv")))
    assert len(fs) == 1, d
    df = pd.read_csv(fs[0])
    return df[df["token"] != "average_all_frames"].set_index("token")


def fmt(v):
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else (f"{v:.2f}" if v not in (0.0, 1.0) else f"{int(v)}")


def main():
    old_d, new_d = f"{EV}/full_s{SEED}_safetyfilter_ec", f"{EV}/full_s{SEED}_safetyfilter_ec_switch"
    old, new = csv_of(old_d), csv_of(new_d)
    sel = json.load(open(SEL_JSON))
    assert sel["seed"] == SEED
    infos = pickle.load(open(INFOS, "rb"))["infos"]
    ev = [x for x in infos if x.get("is_eval_frame")]
    by_log = {}
    for x in ev:
        by_log.setdefault(x["log_name"], []).append((x["timestamp"], str(x["navsim_token"])))
    segs = []
    for ex in sel["examples"]:
        L = sorted(by_log[ex["log"]])
        j = [t for _, t in L].index(ex["token"])
        a = j
        while a > 0 and j - a < W and (L[a][0] - L[a - 1][0]) < 0.6e6:
            a -= 1
        b = j
        while b < len(L) - 1 and b - j < W and (L[b + 1][0] - L[b][0]) < 0.6e6:
            b += 1
        segs.append((ex, [t for _, t in L[a:b + 1]]))
    pk = np.load(os.path.join(new_d, "picks.npz"))
    pidx = {t: i for i, t in enumerate(pk["tokens"].astype(str))}
    m = np.load(DUMP)
    midx = {t: i for i, t in enumerate(m["tokens"].astype(str))}
    pred_new = pickle.load(open(os.path.join(new_d, "navsim_pred.pkl"), "rb"))
    pred_old = pickle.load(open(os.path.join(old_d, "navsim_pred.pkl"), "rb"))

    from navsim.common.dataclasses import SceneFilter, SensorConfig
    from navsim.common.dataloader import SceneLoader
    from navsim.visualization.bev import add_configured_bev_on_ax
    from navsim.visualization.config import AGENT_CONFIG
    from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
    AGENT_CONFIG[TrackedObjectType.EGO]["fill_color_alpha"] = 0.35

    root = Path(os.environ["OPENSCENE_DATA_ROOT"])
    toks = sorted({t for _, ts in segs for t in ts})
    loader = SceneLoader(data_path=root / "navsim_logs" / "test", original_sensor_path=root / "sensor_blobs" / "test",
                         scene_filter=SceneFilter(num_history_frames=4, num_future_frames=10, frame_interval=1, has_route=True,
                                                  log_names=sorted({ex["log"] for ex, _ in segs}), tokens=toks),
                         sensor_config=SensorConfig.build_no_sensors())
    os.makedirs(WORK, exist_ok=True)
    for f in glob.glob(f"{WORK}/*.png"):
        os.remove(f)
    seg_L = []
    for ex, ts in segs:
        mx = 0.0
        for t in ts:
            if t in loader.tokens:
                mx = max(mx, float(m["poses16"][midx[t]][:, :, 0].max()),
                         float(loader.get_scene_from_token(t).get_future_trajectory(8).poses[:, 0].max()))
        seg_L.append(max(20.0, mx + 6.0))
    k = 0
    meta = []
    for e, (ex, ts) in enumerate(segs):
        for t in ts:
            if t not in loader.tokens:
                continue  # SceneLoader 가 route 없는 등으로 만들지 않은 token 은 공식 채점 대상도 아님
            i, q = midx[t], pidx[t]
            poses = m["poses16"][i]
            i_new, i_old = int(pk["new"][q]), int(pk["ec"][q])
            assert np.allclose(pred_new[t], poses[i_new], atol=1e-5), t
            assert np.allclose(pred_old[t], poses[i_old], atol=1e-5), t
            scene = loader.get_scene_from_token(t)
            fr = scene.frames[scene.scene_metadata.num_history_frames - 1]
            fig = plt.figure(figsize=(12.8, 7.2))
            ax = fig.add_axes([0.01, 0.02, 0.56, 0.86])
            add_configured_bev_on_ax(ax, scene.map_api, fr)
            for c in range(16):
                ax.plot(poses[c, :, 1], poses[c, :, 0], color="#7a7a7a", lw=1.0, alpha=0.9, zorder=20)
            human = scene.get_future_trajectory(8).poses
            ax.plot(human[:, 1], human[:, 0], color="#2ca02c", lw=2.0, ls=(0, (2.5, 1.5)), zorder=26)
            ax.plot(poses[i_old, :, 1], poses[i_old, :, 0], color="#1f77b4", lw=2.6, zorder=23)
            ax.plot(poses[i_new, :, 1], poses[i_new, :, 0], color="#d62728", lw=2.6, zorder=24)
            ax.plot(poses[i_new, -1, 1], poses[i_new, -1, 0], "*", color="#d62728", ms=11, zorder=25)
            ax.set_aspect("equal")
            # 보기 범위: 구간 안 후보·사람 궤적 전진 최대값으로 정한 고정 창(구간마다 같은 규칙, 최소 20 m)
            L = seg_L[e]
            ax.set_xlim(0.6 * L, -0.6 * L); ax.set_ylim(-0.25 * L, L)
            ax.set_xticks([]); ax.set_yticks([])
            from matplotlib.lines import Line2D
            hl = [Line2D([], [], color="#7a7a7a", lw=1.2), Line2D([], [], color="#1f77b4", lw=2.6),
                  Line2D([], [], color="#d62728", lw=2.6), Line2D([], [], color="#2ca02c", lw=2.0, ls="--")]
            ax.legend(hl, ["16 candidates", "before switch (filter + comfort)", "final (after switch)", "human"],
                      loc="lower left", fontsize=10, framealpha=0.85)
            tx = fig.add_axes([0.60, 0.02, 0.39, 0.86]); tx.axis("off")
            o, nw = old.loc[t, COLS], new.loc[t, COLS]
            tx.text(0.0, 1.0, "token sub-scores (official CSV)\nbefore switch  →  final", fontsize=13, va="top", weight="bold")
            for r, (sname, c) in enumerate(zip(SHORT, COLS)):
                ov, nv = float(o[c]), float(nw[c])
                same = (np.isnan(ov) and np.isnan(nv)) or abs(ov - nv) < 1e-9
                y = 0.84 - r * 0.07
                tx.text(0.02, y, sname, fontsize=13, va="top", weight="normal" if same else "bold")
                tx.text(0.32, y, f"{fmt(ov)}  →  {fmt(nv)}", fontsize=13, va="top", weight="normal" if same else "bold",
                        color="black" if same else ("#d62728" if nv < ov else "#1a7f37"))
            tx.text(0.02, 0.06, "switched" if i_new != i_old else "kept (no switch)", fontsize=13, va="top",
                    color="#d62728" if i_new != i_old else "#555555", weight="bold")
            lab = f"({chr(97 + e)}) {'gain' if ex['kind'] == 'gain' else 'loss'} example"
            star = "  ◀ example token" if t == ex["token"] else ""
            fig.text(0.01, 0.985, "NAVSIM navtest | PseudoLanguage-VLA final (safe GRPO seed 0 + safety filter + comfort + switch)",
                     fontsize=12, va="top", weight="bold")
            fig.text(0.01, 0.95, f"{lab} | token {t}{star} | 2 Hz eval frames, real time; each frame scored independently",
                     fontsize=10.5, va="top", color="#333333")
            fig.savefig(f"{WORK}/{k:04d}.png", dpi=100)
            plt.close(fig)
            meta.append(dict(frame=k, segment=e, token=t, example=ex["token"], switched=bool(i_new != i_old),
                             epdms_before=float(o["score"]), epdms_after=float(nw["score"])))
            k += 1
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-framerate", "2", "-i", f"{WORK}/%04d.png",
                    "-vf", "fps=10", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-preset", "slow",
                    "-movflags", "+faststart", OUT], check=True)
    json.dump(dict(seed=SEED, window=W, before=old_d, after=new_d, frames=meta), open(OUT.replace(".mp4", ".json"), "w"), indent=1)
    print("->", OUT, k, "frames", f"{os.path.getsize(OUT) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
