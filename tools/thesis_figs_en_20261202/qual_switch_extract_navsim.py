# 수정(2026-12-02): 영문·세리프·무채색 + pptx (사용자 지시)
# 학위논문 그림 navsim_qual_switch 의 1단계(navsim env, CPU): tools/navsim/vis_switch_qual.py 의 예시 선택 규칙·정합 검사를 그대로
#   복사해 쓰고(원본은 수정하지 않음), 장면마다 (a) 지도·주석 BEV 를 무채색 설정으로 글자 없이 래스터로 저장하고
#   (b) 후보 16개·교체 전/후·모델 1순위·사람 궤적과 하위 점수를 npz/json 으로 저장한다.
#   2단계(tools/thesis_figs_en_20261202/make_figs_en.py, hipad_bw env)가 이 산출물로 PDF·PNG·pptx 를 그린다.
# 실행: source scripts/navsim/navsim_env.sh && $NAVSIM_PY tools/thesis_figs_en_20261202/qual_switch_extract_navsim.py \
#         --seed 0 --k 3 --n-fail 1 --out results/thesis_figs_en_20261202/qual_switch
import argparse
import glob
import json
import os
import pickle
import sys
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


def csv_of(d):
    fs = sorted(glob.glob(os.path.join(d, "epdms", "*.csv")))
    assert len(fs) == 1, d
    df = pd.read_csv(fs[0])
    return df[df["token"] != "average_all_frames"].set_index("token")


def pick_tokens(gain, logs, k, n_fail):  # vis_switch_qual.py 와 동일 규칙
    order = sorted(gain.index, key=lambda t: (-gain[t], t))
    succ, used = [], set()
    for t in order:
        if len(succ) == k:
            break
        if gain[t] > 0 and logs[t] not in used:
            succ.append(t); used.add(logs[t])
    fail = []
    for t in sorted(gain.index, key=lambda t: (gain[t], t)):
        if len(fail) == n_fail:
            break
        if gain[t] < 0 and logs[t] not in used:
            fail.append(t); used.add(logs[t])
    return succ, fail


def gray_bev_config():
    """navsim devkit BEV 색을 무채색으로 바꾼다(그림 표시만, 채점과 무관)."""
    from navsim.visualization import config as C
    from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType as T
    from nuplan.common.maps.abstract_map import SemanticMapLayer as M
    ML = C.MAP_LAYER_CONFIG
    for lay in (M.LANE, M.INTERSECTION):
        ML[lay].update(fill_color="#E6E6E6", line_color="#E6E6E6")
    ML[M.WALKWAYS].update(fill_color="#FFFFFF", fill_color_alpha=1.0, line_color="#BFBFBF", line_color_alpha=1.0, line_width=0.6)
    ML[M.CARPARK_AREA].update(fill_color="#FFFFFF", line_color="#BFBFBF", line_color_alpha=1.0, line_width=0.6)
    ML[M.PUDO].update(fill_color="#BFBFBF", fill_color_alpha=0.25, line_color="#BFBFBF")
    ML[M.CROSSWALK].update(fill_color="#BFBFBF", fill_color_alpha=0.6)
    ML[M.BASELINE_PATHS].update(line_color="#808080", line_width=0.6)
    ML[M.LANE_CONNECTOR].update(line_color="#BFBFBF")
    for t, cfg in C.AGENT_CONFIG.items():
        cfg.update(fill_color="#FFFFFF", line_color="#000000", line_width=0.7)
    C.AGENT_CONFIG[T.PEDESTRIAN].update(fill_color="#808080")
    C.AGENT_CONFIG[T.BICYCLE].update(fill_color="#808080")
    C.AGENT_CONFIG[T.EGO].update(fill_color="#BFBFBF", fill_color_alpha=0.5)  # 자차 상자 아래 궤적이 보이도록


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--n-fail", type=int, default=1)
    ap.add_argument("--infos", default="data/infos/navsim_20261019/navsim_navtest.pkl")
    ap.add_argument("--dump", default="results/navsim_safety_filter_apply_20261117/navtest_s{s}_dump/modes.npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--px", type=int, default=900, help="지도 래스터 폭(픽셀)")
    a = ap.parse_args()
    s = a.seed
    old_d, new_d = f"{EV}/full_s{s}_safetyfilter_ec", f"{EV}/full_s{s}_safetyfilter_ec_switch"
    old, new = csv_of(old_d), csv_of(new_d)
    new = new.loc[old.index]
    gain = (new["score"] - old["score"]).astype(float)
    infos = pickle.load(open(a.infos, "rb"))["infos"]
    logs = {x["navsim_token"]: x["log_name"] for x in infos if x.get("is_eval_frame")}
    succ, fail = pick_tokens(gain, logs, a.k, a.n_fail)

    pk = np.load(os.path.join(new_d, "picks.npz"))
    pidx = {t: i for i, t in enumerate(pk["tokens"].astype(str))}
    dump_path = a.dump.format(s=s) if "{s}" in a.dump else a.dump
    if s == 2 and not os.path.exists(dump_path):
        dump_path = "results/navsim_safety_filter_apply_s2_20261118/navtest_s2_dump/modes.npz"
    m = np.load(dump_path)
    midx = {t: i for i, t in enumerate(m["tokens"].astype(str))}
    pred_new = pickle.load(open(os.path.join(new_d, "navsim_pred.pkl"), "rb"))
    pred_old = pickle.load(open(os.path.join(old_d, "navsim_pred.pkl"), "rb"))

    gray_bev_config()
    from navsim.common.dataclasses import SceneFilter, SensorConfig
    from navsim.common.dataloader import SceneLoader
    from navsim.visualization.bev import add_configured_bev_on_ax

    root = Path(os.environ["OPENSCENE_DATA_ROOT"])
    toks = succ + fail
    loader = SceneLoader(data_path=root / "navsim_logs" / "test", original_sensor_path=root / "sensor_blobs" / "test",
                         scene_filter=SceneFilter(num_history_frames=4, num_future_frames=10, frame_interval=1, has_route=True,
                                                  log_names=sorted({logs[t] for t in toks}), tokens=toks),
                         sensor_config=SensorConfig.build_no_sensors())
    os.makedirs(a.out, exist_ok=True)
    meta = []
    for j, t in enumerate(toks):
        i, q = midx[t], pidx[t]
        poses = m["poses16"][i]  # (16, 8, 3) 자차 좌표 x 전진·y 왼쪽
        i_new, i_old, i_sel = int(pk["new"][q]), int(pk["ec"][q]), int(pk["sel"][q])
        assert np.allclose(pred_new[t], poses[i_new], atol=1e-5), t   # 그린 궤적 = 채점된 제출 궤적
        assert np.allclose(pred_old[t], poses[i_old], atol=1e-5), t
        scene = loader.get_scene_from_token(t)
        fr = scene.frames[scene.scene_metadata.num_history_frames - 1]
        human = np.asarray(scene.get_future_trajectory(8).poses)
        L = max(9.0, float(max(poses[:, :, 0].max(), human[:, 0].max())) + 5.0)   # vis_switch_qual.py 와 같은 창 규칙
        xl, yl = (0.6 * L, -0.6 * L), (-0.25 * L, L)   # 그림 x = 자차 y(왼쪽이 +), 그림 y = 자차 x(전진)
        w_in = 3.0
        f = plt.figure(figsize=(w_in, w_in * 1.25 / 1.2))
        ax = f.add_axes([0, 0, 1, 1])
        add_configured_bev_on_ax(ax, scene.map_api, fr)
        ax.set_xlim(*xl); ax.set_ylim(*yl); ax.set_aspect("auto"); ax.axis("off")
        png = os.path.join(a.out, f"map_{chr(97 + j)}.png")
        f.savefig(png, dpi=a.px / w_in)
        plt.close(f)
        o, nw = old.loc[t, COLS], new.loc[t, COLS]
        meta.append(dict(panel=chr(97 + j), token=t, log=logs[t], kind="gain" if t in succ else "loss", gain=float(gain[t]) * 100,
                         cand_model_top1=i_sel, cand_before=i_old, cand_final=i_new, L=L, xlim=list(xl), ylim=list(yl), map_png=png,
                         before={k: float(o[c]) for k, c in zip(SHORT, COLS)}, after={k: float(nw[c]) for k, c in zip(SHORT, COLS)}))
        np.savez(os.path.join(a.out, f"traj_{chr(97 + j)}.npz"), poses16=poses, human=human)
    json.dump(dict(seed=s, k=a.k, n_fail=a.n_fail, before_csv=old_d, after_csv=new_d, dump=dump_path, examples=meta),
              open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    print("saved", a.out, [x["token"] for x in meta])


if __name__ == "__main__":
    sys.exit(main())
