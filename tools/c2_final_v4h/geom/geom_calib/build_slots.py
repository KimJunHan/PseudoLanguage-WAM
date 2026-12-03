# 신규 사본(2026-12-03 22시대): tools/teacher_geom_calib/build_slots.py — 교사 칸 입력만 v4H reghead 기하로 바꿈(# 수정 표시). 표 형식·라벨·짝 규칙 무수정.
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
    # 수정(2026-12-03): 교사 칸 = v4H reghead 기하 npz(build_geom_reghead.py 출력, 점수 ≥ τ 상위 8). 텍스트 칸 대신 같은 키의 객체 사전을 만든다.
    #   name = 머리 클래스, lat/lon = x/y, length/width = l/w, heading = 있음(교통 콘 제외 — 텍스트 규약과 같음), motion = 속력 ≥ 0.5 m/s 이동·아니면 정지,
    #   tvx/tvy = 머리 속도(아래 text_vel 대신), fut = 머리 속도 × 1/2/3 s, ttc = na(머리에 없음), agree = 0(v4H 색인에 순전파-생성 일치율 없음 — 상수).
    z = np.load(G.GEOM_IN)
    ans = {}
    CL = ["car", "truck", "construction_vehicle", "bus", "trailer", "barrier", "motorcycle", "bicycle", "pedestrian", "traffic_cone"]
    part_of = {}
    for f in ("teacher_A.jsonl", "teacher_B.jsonl"):
        p = os.path.join(G.ROOT, os.environ.get("V4H_INDEX", "data/nuscenes/laq_cache_v4h/_index"), f)
        for line in open(p):
            if line.strip():
                r = json.loads(line); part_of[r["token"]] = (r["teacher"], r["part"])
    for k, tok in enumerate(z["tokens"].astype(str)):
        objs = []
        for s in np.where(z["obj_valid"][k])[0]:
            o = z["obj"][k, s]; nm = CL[int(z["obj_cls10"][k, s])]; sp = float(o[6])
            objs.append(dict(name=nm, lat=float(o[0]), lon=float(o[1]), length=float(o[2]), width=float(o[3]),
                             heading=(None if nm == "traffic_cone" else "head"), motion=("moving" if sp >= G.MOVE_TH else "static"),
                             speed=sp, vx=float(z["obj_vel_head"][k, s, 0]), vy=float(z["obj_vel_head"][k, s, 1]),
                             fut=[[float(o[7]), float(o[8])], [float(o[9]), float(o[10])], [float(o[11]), float(o[12])]], ttc=None))
        te, pa = part_of[tok]
        ans[tok] = (te, pa, dict(objects=objs), 0.0)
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
                vx, vy = o["vx"], o["vy"]   # 수정: 머리 속도(텍스트 구간 속도 대신)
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
