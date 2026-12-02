# 신규(2026-11-24): 논문·PPT 정성 그림 — NAVSIM navtest 에서 교체 판정기(최종 선택 단계)가 바꾼 token 의 BEV.
#   사용자 지시 "NAVSIM 최종 결과 정량·정성 평가를 논문·PPT 에 반영". 학습·선택·채점은 하지 않고 기존 결과 파일만 읽는다(CPU).
"""예시 선택 규칙(손으로 고르지 않음):
  시드 s 의 공식 CSV 두 개(교체 전 = full_s{s}_safetyfilter_ec, 교체 후 = full_s{s}_safetyfilter_ec_switch)에서
  token EPDMS 차이 g = 교체 후 − 교체 전 을 구한다.
  성공 예: g 내림차순(동점이면 token 문자열 오름차순), 로그당 하나씩 앞에서 k 개.
  실패 예: g 오름차순(같은 동점 규칙), 성공 예와 다른 로그에서 로그당 하나씩 앞에서 n_fail 개.
그림: navsim devkit 의 지도·주석 BEV(add_configured_bev_on_ax) 위에 후보 16 개(회색), 모델 원래 1순위(점선, 다를 때만),
  교체 전 선택(파랑), 최종 선택(빨강), 사람 운전 궤적(초록 점선). 아래에 token 하위 점수 교체 전 → 후.
사용(navsim conda env, 환경변수는 scripts/navsim 과 같게):
  python tools/navsim/vis_switch_qual.py --seed 0 --k 3 --n-fail 1 --out docs/iv/figures/navsim_qual_switch
"""
import argparse
import glob
import json
import os
import pickle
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


def pick_tokens(gain, logs, k, n_fail):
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


def fmt(v):
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else (f"{v:.2f}" if v not in (0.0, 1.0) else f"{int(v)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--n-fail", type=int, default=1)
    ap.add_argument("--infos", default="data/infos/navsim_20261019/navsim_navtest.pkl")
    ap.add_argument("--dump", default="results/navsim_safety_filter_apply_20261117/navtest_s{s}_dump/modes.npz")
    ap.add_argument("--out", required=True)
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

    from navsim.common.dataclasses import SceneFilter, SensorConfig
    from navsim.common.dataloader import SceneLoader
    from navsim.visualization.bev import add_configured_bev_on_ax
    from navsim.visualization.config import AGENT_CONFIG
    from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
    AGENT_CONFIG[TrackedObjectType.EGO]["fill_color_alpha"] = 0.35  # 자차 상자 아래 궤적이 보이도록(그림 표시만)

    root = Path(os.environ["OPENSCENE_DATA_ROOT"])
    toks = succ + fail
    loader = SceneLoader(data_path=root / "navsim_logs" / "test", original_sensor_path=root / "sensor_blobs" / "test",
                         scene_filter=SceneFilter(num_history_frames=4, num_future_frames=10, frame_interval=1, has_route=True,
                                                  log_names=sorted({logs[t] for t in toks}), tokens=toks),
                         sensor_config=SensorConfig.build_no_sensors())
    n = len(toks)
    fig = plt.figure(figsize=(1.95 * n, 3.55))
    gs = fig.add_gridspec(2, n, height_ratios=[2.35, 1.0], hspace=0.04, wspace=0.06)
    meta = []
    for j, t in enumerate(toks):
        i, q = midx[t], pidx[t]
        poses = m["poses16"][i]  # (16, 8, 3) 자차 좌표 x 전진·y 왼쪽
        i_new, i_old, i_sel = int(pk["new"][q]), int(pk["ec"][q]), int(pk["sel"][q])
        # 정합: 그림의 궤적이 실제로 채점된 제출 궤적과 같은지 확인
        assert np.allclose(pred_new[t], poses[i_new], atol=1e-5), t
        assert np.allclose(pred_old[t], poses[i_old], atol=1e-5), t
        scene = loader.get_scene_from_token(t)
        fr = scene.frames[scene.scene_metadata.num_history_frames - 1]
        ax = fig.add_subplot(gs[0, j])
        add_configured_bev_on_ax(ax, scene.map_api, fr)
        for c in range(16):
            ax.plot(poses[c, :, 1], poses[c, :, 0], color="#7a7a7a", lw=0.7, alpha=0.9, zorder=20)
            ax.plot(poses[c, -1, 1], poses[c, -1, 0], "o", color="#7a7a7a", ms=1.6, zorder=20)
        human = scene.get_future_trajectory(8).poses
        ax.plot(human[:, 1], human[:, 0], color="#2ca02c", lw=1.3, ls=(0, (2.5, 1.5)), zorder=26, label="human")
        if i_sel not in (i_old, i_new):
            ax.plot(poses[i_sel, :, 1], poses[i_sel, :, 0], color="#555555", lw=1.0, ls=":", zorder=21, label="model top-1")
        ax.plot(poses[i_old, :, 1], poses[i_old, :, 0], color="#1f77b4", lw=1.8, zorder=23, label="before switch (filter + comfort)")
        ax.plot(poses[i_new, :, 1], poses[i_new, :, 0], color="#d62728", lw=1.8, zorder=24, label="final (after switch)")
        ax.plot(poses[i_new, -1, 1], poses[i_new, -1, 0], "*", color="#d62728", ms=6, zorder=25)
        ax.plot(poses[i_old, -1, 1], poses[i_old, -1, 0], "s", color="#1f77b4", ms=3.5, zorder=24)
        ax.set_aspect("equal")
        # 보기 범위: 후보·사람 궤적 전진 최대값에 맞춘 고정 비율 창(장면마다 같은 규칙)
        L = max(9.0, float(max(poses[:, :, 0].max(), human[:, 0].max())) + 5.0)
        ax.set_xlim(0.6 * L, -0.6 * L)  # 왼쪽이 +y
        ax.set_ylim(-0.25 * L, L)
        ax.set_xticks([]); ax.set_yticks([])
        kind = "gain" if t in succ else "loss"
        ax.set_title(f"({chr(97 + j)}) {kind}: token EPDMS {gain[t] * 100:+.0f}", fontsize=8, pad=2,
                     color="#d62728" if t in fail else "black")
        tx = fig.add_subplot(gs[1, j]); tx.axis("off")
        o, nw = old.loc[t, COLS], new.loc[t, COLS]
        lines = []
        for sname, c in zip(SHORT, COLS):
            ov, nv = float(o[c]), float(nw[c])
            same = (np.isnan(ov) and np.isnan(nv)) or (abs(ov - nv) < 1e-9)
            lines.append((sname, f"{fmt(ov)} → {fmt(nv)}", same))
        for r, (sname, txt, same) in enumerate(lines):
            y = 1.0 - r * 0.105
            w = "normal" if same else "bold"
            tx.text(0.02, y, sname, fontsize=6.3, va="top", weight=w, family="DejaVu Sans")
            tx.text(0.38, y, txt, fontsize=6.3, va="top", weight=w, family="DejaVu Sans")
        meta.append(dict(token=t, log=logs[t], kind=kind, gain=float(gain[t]) * 100, cand_model_top1=i_sel, cand_before=i_old,
                         cand_final=i_new, before={k: float(o[c]) for k, c in zip(SHORT, COLS)},
                         after={k: float(nw[c]) for k, c in zip(SHORT, COLS)}))
    h, l = fig.axes[0].get_legend_handles_labels()
    for ax in fig.axes:
        hh, ll = ax.get_legend_handles_labels()
        for x, y in zip(hh, ll):
            if y not in l:
                h.append(x); l.append(y)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color="#9a9a9a", lw=0.8)] + h; l = ["16 candidates"] + l
    fig.legend(h, l, loc="upper center", ncol=len(l), fontsize=6.5, frameon=False, bbox_to_anchor=(0.5, 1.005), handlelength=1.8)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.90, bottom=0.0)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fig.savefig(a.out + ".pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(a.out + ".png", dpi=220, bbox_inches="tight", pad_inches=0.02)
    rule = dict(seed=s, k=a.k, n_fail=a.n_fail, rule="gain = token EPDMS(switch) - token EPDMS(before switch), official CSVs; "
                "success = top-k by gain desc (tie: token asc), one per log; failure = bottom n_fail by gain asc, other logs",
                before_csv=old_d, after_csv=new_d, dump=dump_path,
                n_gain_pos=int((gain > 1e-9).sum()), n_gain_neg=int((gain < -1e-9).sum()), n=int(len(gain)), examples=meta)
    json.dump(rule, open(a.out + ".json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps(rule, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
