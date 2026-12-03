# 수정(2026-12-03): 새 파일 — ablation 실험 2 재구성(사용자 12-03 17시): (i) 존재 = nuScenes GT 주석과 클래스별 비교,
#   (ii) 거리·속도 = GT 짝(클래스 일치 2 m) 물체에서 교사 보고값 vs LiDAR·레이더 측정값. CPU 전용, 새 생성 없음.
"""docs/ablation_teacher_2fold_20261203.md §3b 규칙.
  python tools/ablation_teacher_2fold/exist_geom.py build --jobs 32 [--with_exp1]   # → eg_pred.pkl, eg_gt.pkl, eg_pair.pkl
"""
import argparse
import glob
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
import tg_common as T  # noqa: E402
import build_table as BT  # noqa: E402
import common_v2 as C2  # noqa: E402

OUT = ROOT / "results/ablation_teacher_2fold_20261203"
GATES = (1.0, 2.0, 4.0)
MAX_R = 50.0
G = {}


def _init(state):
    G.update(state)


def greedy_cls(tp, tn, gp, gn, gate, class_aware=True):
    pairs = {}
    if len(tp) == 0 or len(gp) == 0:
        return pairs
    D = np.linalg.norm(tp[:, None, :] - gp[None, :, :], axis=2)
    if class_aware:
        D = np.where(np.asarray(tn)[:, None] == np.asarray(gn)[None, :], D, np.inf)
    ui, uj = set(), set()
    for f in np.argsort(D, axis=None, kind="stable"):
        i, j = np.unravel_index(f, D.shape)
        if D[i, j] > gate:
            break
        if i in ui or j in uj:
            continue
        ui.add(i); uj.add(j); pairs[int(i)] = int(j)
    return pairs


def _frame(k):
    info, split, srcs, vis, label8 = G["items"][k]
    tok = info["token"]; scene = info["scene_token"]
    pts = np.fromfile(os.path.join(T.ROOT, info["lidar_path"]), dtype=np.float32).reshape(-1, 5)[:, :3].astype(np.float64)
    rr = np.hypot(pts[:, 0], pts[:, 1])
    gsel = (rr > 3) & (rr < 20) & (pts[:, 2] < -1.0)
    zg = float(np.median(pts[gsel, 2])) if gsel.sum() > 50 else -1.84
    ng = pts[(pts[:, 2] > zg + 0.3)]
    rp, rv, ro = BT._radar_points(G["radar"][tok])
    boxes = np.asarray(info["gt_boxes"], float); names = np.asarray(info["gt_names"]); vel = np.asarray(info["gt_velocity"], float)
    npl = np.asarray(info["num_lidar_pts"]); npr = np.asarray(info["num_radar_pts"])
    r_all = np.hypot(boxes[:, 0], boxes[:, 1]) if len(boxes) else np.zeros(0)
    # nuScenes 검출 평가 규칙: 10 클래스, LiDAR+레이더 점 ≥ 1. 거리 ≤ 50 m(클래스별 평가 반경 최대값).
    cand = np.where(np.isin(names, T.DET) & ((npl + npr) >= 1) & (r_all <= MAX_R))[0]
    gp = boxes[cand, :2]; gn = names[cand]
    gmov = np.array([bool(np.isfinite(vel[j]).all() and np.hypot(*vel[j]) >= T.MOVE_TH) for j in cand], bool)
    # GT 상자별 센서 측정(짝 물체에서 씀)
    meas = {}
    for jj, j in enumerate(cand):
        b = boxes[j]
        m = T.inbox_mask(ng, b, pad=0.0, use_z=True)
        q = ng[m, :2]
        d = dict(n_l=int(m.sum()))
        if len(q) >= 3:
            rq = np.hypot(q[:, 0], q[:, 1])
            d["r_L_med"] = float(np.median(rq)); d["r_L_near"] = float(np.percentile(rq, 5))
        if len(rp):
            mr = T.inbox_mask(np.concatenate([rp, np.zeros((len(rp), 1))], 1), b, pad=T.RADAR_PAD, use_z=False)
        else:
            mr = np.zeros(0, bool)
        d["n_r"] = int(mr.sum())
        if mr.sum():
            dd = rp[mr] - ro[mr]; u = dd / np.linalg.norm(dd, axis=1, keepdims=True)
            um = u.mean(0); um = um / np.linalg.norm(um)
            d["u"] = um; d["vr_radar"] = float(np.median((rv[mr] * u).sum(1)))
            v = vel[j]
            d["vr_gtann"] = float(v @ um) if np.isfinite(v).all() else np.nan
        meas[jj] = d
    P, Gr, Pa = [], [], []
    for src, (teacher, text) in srcs.items():
        objs = C2.parse_answer(text)["objects"]
        tp = np.array([[o["lat"], o["lon"]] for o in objs], float).reshape(-1, 2)
        tn = [o["name"] for o in objs]
        M = {g: greedy_cls(tp, tn, gp, gn, g) for g in GATES}
        Mag = greedy_cls(tp, tn, gp, gn, 2.0, class_aware=False)
        inv = {g: {j: i for i, j in M[g].items()} for g in GATES}
        for i, o in enumerate(objs):
            r_rep = float(np.hypot(*tp[i]))
            row = dict(split=split, token=tok, scene=scene, src=src, teacher=teacher, slot=i, name=o["name"], r_rep=r_rep,
                       motion=o["motion"], ttc=o["ttc"])
            for g in GATES:
                row[f"tp{g:.0f}"] = i in M[g]
            row["ag_gt_name"] = str(gn[Mag[i]]) if i in Mag else None
            P.append(row)
        for jj, j in enumerate(cand):
            row = dict(split=split, token=tok, scene=scene, src=src, teacher=teacher, name=str(gn[jj]), r_gt=float(r_all[j]),
                       moving=bool(gmov[jj]), vis=vis[j], n_lidar=int(npl[j]), label8=int(j) in label8)
            for g in GATES:
                row[f"cov{g:.0f}"] = jj in inv[g]
            Gr.append(row)
        for i, jj in M[2.0].items():
            o = objs[i]; j = cand[jj]; d = meas[jj]
            x, y = tp[i]
            if o["motion"] == "moving" and o["vel_sector"] is not None and o["speed"] is not None:
                vt = T.sec_unit(o["vel_sector"]) * float(o["speed"]); sp = float(o["speed"])
            elif o["motion"] == "static":
                vt = np.zeros(2); sp = 0.0
            else:
                vt = None; sp = np.nan
            v = vel[j]
            row = dict(split=split, token=tok, scene=scene, src=src, teacher=teacher, slot=i, name=o["name"],
                       r_rep=float(np.hypot(x, y)), r_gt=float(r_all[j]), pos_err=float(np.hypot(x - boxes[j, 0], y - boxes[j, 1])),
                       moving=bool(gmov[jj]), rep_motion=o["motion"], vis=vis[j], n_lidar_ann=int(npl[j]), n_l=d["n_l"], n_r=d["n_r"],
                       r_L_med=d.get("r_L_med", np.nan), r_L_near=d.get("r_L_near", np.nan),
                       speed_rep=sp, speed_gt=float(np.hypot(*v)) if np.isfinite(v).all() else np.nan,
                       vr_radar=d.get("vr_radar", np.nan), vr_gtann=d.get("vr_gtann", np.nan),
                       vr_rep=float(vt @ d["u"]) if ("u" in d and vt is not None) else np.nan)
            Pa.append(row)
    return P, Gr, Pa


def build(a):
    t0 = time.time()
    fr = json.load(open(OUT / "frames.json"))["frames"]
    train_toks = {f["token"] for f in fr}
    cache = {}
    for t in "AB":
        for line in open(ROOT / f"data/nuscenes/laq_cache/_index/teacher_{t}.jsonl"):
            e = json.loads(line)
            if e["part"].startswith("val") or e["token"] in train_toks:
                cache[e["token"]] = (e["teacher"], e["gen_text"])
    regen = {}
    if a.with_exp1:
        for p in glob.glob(str(OUT / "gen/teacher_*.jsonl")):
            for line in open(p):
                e = json.loads(line)
                regen[(e["token"], e["role"])] = (e["teacher"], e["gen_text"])
    gt, lab = {}, {}
    for split in ("train", "val"):
        for line in open(ROOT / f"data/vla_teacher/v2/teacher_gt_{split}.jsonl"):
            r = json.loads(line)
            if split == "val" or r["token"] in train_toks:
                gt[r["token"]] = r["answer"]
                tg = r["targets"] if isinstance(r["targets"], dict) else None
                lab[r["token"]] = {int(o["box_index"]) for o in tg["objects"]} if tg else set()
    from nuscenes.nuscenes import NuScenes
    from pyquaternion import Quaternion
    nusc = NuScenes(version="v1.0-trainval", dataroot=T.NUSC_ROOT, verbose=False)
    items = []
    for split, pkl in (("val", T.INFO_VAL), ("train", os.path.join(T.ROOT, "data/infos/nuscenes_infos_train.pkl"))):
        infos = pickle.load(open(pkl, "rb"))["infos"]   # 프로젝트 자체 생성 infos(신뢰 경로)
        if split == "train":
            infos = [i for i in infos if i["token"] in train_toks]
        for info in infos:
            tk = info["token"]
            anns = nusc.get("sample", tk)["anns"]
            if len(anns) != len(info["gt_names"]):
                raise RuntimeError(f"{tk}: infos 상자 {len(info['gt_names'])} != 주석 {len(anns)} — 가시도 대응 불가")
            vis = [int(nusc.get("sample_annotation", x)["visibility_token"]) for x in anns]
            srcs = {"teacher": cache[tk], "gt_tok": ("GT", gt[tk])}
            if a.with_exp1:
                for role in ("infold", "oof"):
                    if (tk, role) in regen:
                        srcs[f"regen_{role}"] = regen[(tk, role)]
            items.append((info, split, srcs, vis, lab[tk]))
    radar = {}
    for info, *_ in items:
        R_l2g, t_l2g = T.lidar2global(info)
        smp = nusc.get("sample", info["token"])
        lst = []
        for ch in T.RADARS:
            sd = nusc.get("sample_data", smp["data"][ch])
            cs = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
            ep = nusc.get("ego_pose", sd["ego_pose_token"])
            Rc = Quaternion(cs["rotation"]).rotation_matrix; tc = np.array(cs["translation"])
            Re = Quaternion(ep["rotation"]).rotation_matrix; te = np.array(ep["translation"])
            Rg = Re @ Rc; tg_ = Re @ tc + te
            R = R_l2g.T @ Rg; t = R_l2g.T @ (tg_ - t_l2g)
            lst.append((os.path.join(T.NUSC_ROOT, sd["filename"]), R, t, R))
        radar[info["token"]] = lst
    print(f"색인 {len(items)} 프레임 {time.time() - t0:.0f}s", flush=True)
    P, Gr, Pa = [], [], []
    with Pool(a.jobs, initializer=_init, initargs=(dict(items=items, radar=radar),)) as p:
        for n, (x, y, z) in enumerate(p.imap(_frame, range(len(items)), chunksize=8)):
            P += x; Gr += y; Pa += z
    import pandas as pd
    sfx = "_exp1" if a.with_exp1 else ""
    pd.DataFrame(P).to_pickle(OUT / f"eg_pred{sfx}.pkl")
    pd.DataFrame(Gr).to_pickle(OUT / f"eg_gt{sfx}.pkl")
    pd.DataFrame(Pa).to_pickle(OUT / f"eg_pair{sfx}.pkl")
    print("완료", len(P), len(Gr), len(Pa), f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["build"])
    ap.add_argument("--jobs", type=int, default=32)
    ap.add_argument("--with_exp1", action="store_true")
    build(ap.parse_args())
