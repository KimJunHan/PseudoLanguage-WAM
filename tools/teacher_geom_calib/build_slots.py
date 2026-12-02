# 신규(2026-12-01): 교사 칸 표 + 프레임 표(train·val). CPU 전용. docs/teacher_geom_calib_velocity_20261201.md §1·§2.
#   칸 표 = 교사 출력 특징(GT 없음) + 라벨 열(g_ 접두: 2/4 m 짝 GT 위치·속도). 프레임 표 = 장면 순서·자세·후보 GT(재짝용).
#   사용: PYTHONPATH=. OMP_NUM_THREADS=1 python tools/teacher_geom_calib/build_slots.py
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tgc_common as G  # noqa: E402
from tgc_common import T  # noqa: E402

C2 = T.C2
C1 = T.C1


def main():
    t0 = time.time()
    scenes = {s["token"]: s for s in json.load(open(os.path.join(G.ROOT, "data/nuscenes/v1.0-trainval/scene.json")))}
    ans = {}
    for f in ("teacher_A.jsonl", "teacher_B.jsonl"):
        for line in open(os.path.join(G.ROOT, "data/nuscenes/laq_cache/_index", f)):
            r = json.loads(line)
            if r["token"] in ans:
                raise RuntimeError("token 중복 " + r["token"])
            ans[r["token"]] = (r["teacher"], r["part"], C2.parse_answer(r["gen_text"]), float(r.get("fwd_gen_agree", np.nan)))
    print("교사 답", len(ans), f"{time.time() - t0:.0f}s", flush=True)
    rows, frames = [], []
    for split in ("train", "val"):
        infos = pickle.load(open(os.path.join(G.ROOT, f"data/infos/nuscenes_infos_{split}.pkl"), "rb"))["infos"]
        infos = sorted(infos, key=lambda i: (i["scene_token"], i["timestamp"]))
        prev_scene, k_in = None, 0
        for info in infos:
            tok = info["token"]
            if tok not in ans:
                raise RuntimeError(f"교사 답 없음 {tok}")
            teacher, part, p, agree = ans[tok]
            if not part.startswith(split):
                raise RuntimeError(f"part 불일치 {tok} {part} {split}")
            sc = info["scene_token"]
            k_in = k_in + 1 if sc == prev_scene else 0
            prev_scene = sc
            R, tvec = T.lidar2global(info)
            desc = scenes[sc]["description"]
            boxes = np.asarray(info["gt_boxes"], float); names = np.asarray(info["gt_names"]); vel = np.asarray(info["gt_velocity"], float)
            npts = np.asarray(info["num_lidar_pts"])
            r_all = np.hypot(boxes[:, 0], boxes[:, 1]) if len(boxes) else np.zeros(0)
            cand = np.where(np.isin(names, G.DET) & (npts >= 1) & (r_all <= T.CAND_R))[0]
            gp, gn, gv = boxes[cand, :2], names[cand], vel[cand]
            objs = p["objects"]
            tp = np.array([[o["lat"], o["lon"]] for o in objs], float).reshape(-1, 2); tn = [o["name"] for o in objs]
            m2 = G.match_frame(tp, tn, gp, gn, 2.0); m4 = G.match_frame(tp, tn, gp, gn, 4.0)
            frames.append(dict(token=tok, split=split, scene=sc, k=k_in, ts=info["timestamp"], R=R, t=tvec, cond=T.condition(desc),
                               city=info["map_location"].split("-")[0], ego_speed=C1.ego_speed_from_status(info["ego_status"]),
                               gp=gp.astype(np.float32), gn=gn, gv=gv.astype(np.float32), n_slots=len(objs), teacher=teacher, agree=agree))
            for i, o in enumerate(objs):
                vx, vy = G.text_vel(o["motion"], o["vel_sector"], o["speed"])
                fut = [(f if f is not None else (np.nan, np.nan)) for f in (o.get("fut") or [None] * 3)]
                same = [j for j in range(len(objs)) if j != i and tn[j] == o["name"]]
                dup = float(np.min(np.linalg.norm(tp[same] - tp[i], axis=1))) if same else 99.0
                row = dict(token=tok, split=split, scene=sc, slot=i, name=o["name"], x=o["lat"], y=o["lon"], l=o["length"], w=o["width"],
                           has_head=o.get("heading") not in (None, "na"), motion=o["motion"], speed=(o["speed"] if o["speed"] is not None else np.nan),
                           tvx=vx, tvy=vy, f1x=fut[0][0], f1y=fut[0][1], f2x=fut[1][0], f2y=fut[1][1], f3x=fut[2][0], f3y=fut[2][1],
                           ttc=o.get("ttc") or "na", dup_dist=dup)
                j2 = m2.get(i); j4 = m4.get(i)
                row["m2"] = j2 is not None; row["m4"] = j4 is not None
                row["g2x"], row["g2y"], row["g2vx"], row["g2vy"] = (gp[j2, 0], gp[j2, 1], gv[j2, 0], gv[j2, 1]) if j2 is not None else (np.nan,) * 4
                row["g4x"], row["g4y"] = (gp[j4, 0], gp[j4, 1]) if j4 is not None else (np.nan, np.nan)
                rows.append(row)
        print(split, len(infos), f"{time.time() - t0:.0f}s", flush=True)
    S = pd.DataFrame(rows); F = pd.DataFrame(frames)
    F["fold"] = [G.scene_fold(s) if sp == "train" else -1 for s, sp in zip(F.scene, F.split)]
    S = S.merge(F[["token", "k", "ts", "cond", "city", "ego_speed", "n_slots", "agree", "fold", "teacher"]], on="token", how="left")
    os.makedirs(G.OUT, exist_ok=True)
    S.to_pickle(G.SLOTS); F.to_pickle(G.FRAMES)
    print("칸", len(S), "프레임", len(F), f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
