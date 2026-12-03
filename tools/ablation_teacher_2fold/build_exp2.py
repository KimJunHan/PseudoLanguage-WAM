# 수정(2026-12-03): 새 파일 — ablation 교사 2-fold 실험 2(docs/ablation_teacher_2fold_20261203.md §3, CPU 전용, 새 생성 없음).
"""학생이 받는 교사 A·B 캐시 답 / 정답 토큰의 보고 물체 기하 vs LiDAR·레이더(평가 기준으로만).
  python tools/ablation_teacher_2fold/build_exp2.py --jobs 24      # → exp2_objects.pkl, exp2_missed.pkl
"""
import argparse
import json
import math
import os
import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/teacher_geometry_sensors"))
import tg_common as T  # noqa: E402  (tools/vla_teacher 경로도 추가)
import build_table as BT  # noqa: E402
import common_v2 as C2  # noqa: E402

OUT = ROOT / "results/ablation_teacher_2fold_20261203"
G = {}


def _init(state):
    G.update(state)


def yaw_of(sec, x, y):
    if sec is None:
        return math.atan2(y, x)       # 시선 방향
    u = T.sec_unit(sec)               # (x, y) = (sin b, cos b)
    return math.atan2(u[1], u[0])


def _frame(k):
    info, split, recs = G["items"][k]
    tok = info["token"]
    pts = np.fromfile(os.path.join(T.ROOT, info["lidar_path"]), dtype=np.float32).reshape(-1, 5)[:, :3].astype(np.float64)
    rr = np.hypot(pts[:, 0], pts[:, 1])
    gsel = (rr > 3) & (rr < 20) & (pts[:, 2] < -1.0)
    zg = float(np.median(pts[gsel, 2])) if gsel.sum() > 50 else -1.84
    ng = pts[(pts[:, 2] > zg + 0.3) & (pts[:, 2] < zg + 3.5)]
    rp, rv, ro = BT._radar_points(G["radar"][tok])
    boxes = np.asarray(info["gt_boxes"], float); names = np.asarray(info["gt_names"]); vel = np.asarray(info["gt_velocity"], float)
    npts = np.asarray(info["num_lidar_pts"])
    r_all = np.hypot(boxes[:, 0], boxes[:, 1]) if len(boxes) else np.zeros(0)
    isdet = np.isin(names, T.DET)
    cand = np.where(isdet & (npts >= 5) & (r_all <= 50))[0]
    allgt = np.where(isdet & (npts >= 1))[0]
    scene = info["scene_token"]
    orows, mrows = [], []
    for src, (teacher, text) in recs.items():
        objs = C2.parse_answer(text)["objects"]
        op = np.array([[o["lat"], o["lon"]] for o in objs], float).reshape(-1, 2)
        for i, o in enumerate(objs):
            x, y = o["lat"], o["lon"]
            b = np.array([x, y, 0.0, o["length"], o["width"], 1.0, yaw_of(o["heading"], x, y)])
            m_in = T.inbox_mask(ng, b, pad=0.0, use_z=False)
            m_pad = T.inbox_mask(ng, b, pad=0.5, use_z=False)
            q = ng[m_pad, :2]
            row = dict(split=split, token=tok, scene=scene, src=src, teacher=teacher, slot=i, name=o["name"], x=x, y=y,
                       r_rep=float(np.hypot(x, y)), motion=o["motion"], speed=o["speed"], n_in=int(m_in.sum()), n_pad=int(m_pad.sum()))
            if len(q):
                row["r_L_cen"] = float(np.hypot(*q.mean(0))); row["r_L_min"] = float(np.hypot(q[:, 0], q[:, 1]).min())
            else:
                row["r_L_cen"] = row["r_L_min"] = np.nan
            # 가장 가까운 GT(클래스 무관, ≥1 LiDAR 점) — 이동/정지 GT 상태
            if len(allgt):
                d = np.linalg.norm(boxes[allgt, :2] - np.array([x, y]), axis=1)
                j = int(np.argmin(d))
                row["gt_d"] = float(d[j]); gj = allgt[j]
                v = vel[gj]
                row["gt_moving"] = bool(np.isfinite(v).all() and np.hypot(*v[:2]) >= T.MOVE_TH)
                row["gt_r"] = float(r_all[gj])
            else:
                row["gt_d"], row["gt_moving"], row["gt_r"] = np.inf, False, np.nan
            # 레이더
            if len(rp):
                mr = T.inbox_mask(np.concatenate([rp, np.zeros((len(rp), 1))], 1), b, pad=T.RADAR_PAD, use_z=False)
            else:
                mr = np.zeros(0, bool)
            row["n_radar"] = int(mr.sum())
            if mr.sum():
                d = rp[mr] - ro[mr]; u = d / np.linalg.norm(d, axis=1, keepdims=True)
                vr = (rv[mr] * u).sum(1)
                um = u.mean(0); um = um / np.linalg.norm(um)
                if o["motion"] == "moving" and o["vel_sector"] is not None and o["speed"] is not None:
                    vt = T.sec_unit(o["vel_sector"]) * float(o["speed"])
                else:
                    vt = np.zeros(2)
                row["vr_radar"] = float(np.median(vr)); row["vr_rep"] = float(vt @ um)
            else:
                row["vr_radar"] = row["vr_rep"] = np.nan
            orows.append(row)
        # 놓침: LiDAR 점 ≥ 5 인 GT(10 클래스, ≤ 50 m) 중 보고 물체(클래스 무관) 2 m 안에 없는 것
        for j in cand:
            d = np.linalg.norm(op - boxes[j, :2], axis=1).min() if len(op) else np.inf
            v = vel[j]
            mrows.append(dict(split=split, token=tok, scene=scene, src=src, teacher=teacher, name=str(names[j]),
                              r_gt=float(r_all[j]), n_lidar=int(npts[j]), covered=bool(d <= 2.0),
                              gt_moving=bool(np.isfinite(v).all() and np.hypot(*v[:2]) >= T.MOVE_TH)))
    return orows, mrows, dict(token=tok, split=split, zg=zg, n_ng=len(ng), n_radar=len(rp))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=24)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    fr = json.load(open(OUT / "frames.json"))["frames"]
    train_toks = {f["token"] for f in fr}
    cache = {}
    for t in "AB":
        for line in open(ROOT / f"data/nuscenes/laq_cache/_index/teacher_{t}.jsonl"):
            e = json.loads(line)
            if e["part"].startswith("val") or e["token"] in train_toks:
                if not e["parse_ok"]:
                    raise RuntimeError(f"{e['token']} 캐시 파싱 실패")
                cache[e["token"]] = (e["teacher"], e["gen_text"])
    gt = {}
    for split in ("train", "val"):
        for line in open(ROOT / f"data/vla_teacher/v2/teacher_gt_{split}.jsonl"):
            r = json.loads(line)
            if split == "val" or r["token"] in train_toks:
                gt[r["token"]] = r["answer"]
    items = []
    for split, pkl in (("val", T.INFO_VAL), ("train", os.path.join(T.ROOT, "data/infos/nuscenes_infos_train.pkl"))):
        infos = pickle.load(open(pkl, "rb"))["infos"]
        if split == "train":
            infos = [i for i in infos if i["token"] in train_toks]
            if len(infos) != len(train_toks):
                raise RuntimeError("train 표본 누락")
        for info in infos:
            tk = info["token"]
            items.append((info, split, {"teacher": cache[tk], "gt": ("GT", gt[tk])}))
    if a.limit:
        items = items[:a.limit]
    radar, cond = BT.build_radar_index([x[0] for x in items])
    print(f"색인 {len(items)} 프레임 {time.time() - t0:.0f}s", flush=True)
    O, M, F = [], [], []
    with Pool(a.jobs, initializer=_init, initargs=(dict(items=items, radar=radar),)) as p:
        for n, (o, m, f) in enumerate(p.imap(_frame, range(len(items)), chunksize=8)):
            O += o; M += m; F.append(f)
            if n % 1000 == 0:
                print(n, f"{time.time() - t0:.0f}s", flush=True)
    import pandas as pd
    sfx = f"_lim{a.limit}" if a.limit else ""
    pd.DataFrame(O).to_pickle(OUT / f"exp2_objects{sfx}.pkl")
    pd.DataFrame(M).to_pickle(OUT / f"exp2_missed{sfx}.pkl")
    pd.DataFrame(F).to_pickle(OUT / f"exp2_frames{sfx}.pkl")
    print("완료", len(O), len(M), f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
