# 수정(2026-12-01): 사용자 지시 "교사 Qwen 인지 depth·속도·동적 객체 vs LiDAR·레이더·모델" — 새 파일(CPU 전용, 새 추론 없음).
"""물체 표 만들기(docs/teacher_geometry_vs_sensors_20261201.md §2 규칙).

  python tools/teacher_geometry_sensors/build_table.py preds  --jobs 4    # 12 개 results_nusc.json → 점수 ≥ 0.3 압축(pkl)
  python tools/teacher_geometry_sensors/build_table.py objects --jobs 12  # 표본별 교사·GT·LiDAR·레이더·모델 → gt_table.pkl, teacher_table.pkl
"""
import argparse
import json
import os
import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tg_common as T  # noqa: E402

PRED_DIR = os.path.join(T.OUT_DIR, "model_preds")


# ---------------------------------------------------------------- 1) 모델 예측 압축
def _one_run(run):
    m, k = run.rsplit("_s", 1)
    src = os.path.join(T.ROOT, T.MODELS[m][0].format(k=k), "results_nusc.json")
    out = os.path.join(PRED_DIR, f"{run}.pkl")
    if os.path.exists(out):
        return run, "exists"
    t0 = time.time()
    d = json.load(open(src))["results"]
    comp = {}
    n_all = n_keep = 0
    for tok, lst in d.items():
        n_all += len(lst)
        keep = [p for p in lst if p["detection_score"] >= T.SCORE_TH]
        n_keep += len(keep)
        comp[tok] = dict(
            name=np.array([p["detection_name"] for p in keep]),
            score=np.array([p["detection_score"] for p in keep], np.float32),
            xyz=np.array([p["translation"] for p in keep], np.float64).reshape(-1, 3),
            xy=np.array([p["translation"][:2] for p in keep], np.float64).reshape(-1, 2),
            vel=np.array([p["velocity"][:2] for p in keep], np.float64).reshape(-1, 2),
            size=np.array([p["size"] for p in keep], np.float64).reshape(-1, 3),     # w, l, h (nuScenes)
            rot=np.array([p["rotation"] for p in keep], np.float64).reshape(-1, 4))
    pickle.dump(dict(src=src, n_samples=len(d), n_all=n_all, n_keep=n_keep, preds=comp), open(out + ".tmp", "wb"), protocol=4)
    os.replace(out + ".tmp", out)
    return run, f"{len(d)} 표본, 예측 {n_all} → 점수≥{T.SCORE_TH} {n_keep}, {time.time() - t0:.0f}s"


# ---------------------------------------------------------------- 2) 표본별 물체 표
G = {}


def _init(state):
    G.update(state)
    os.environ.setdefault("OMP_NUM_THREADS", "1")


def _radar_points(rad):
    """rad: [(path, R_r2l (3,3), t_r2l (3,), Rv (3,3))] → (pts (N,2) 라이다 BEV, vel (N,2), origin (N,2))."""
    from nuscenes.utils.data_classes import RadarPointCloud
    P, V, O = [], [], []
    for path, R, t, Rv in rad:
        pc = RadarPointCloud.from_file(path)     # devkit 기본 필터
        p = pc.points
        if p.shape[1] == 0:
            continue
        xyz = (R @ p[:3]).T + t
        v = (Rv @ np.vstack([p[8], p[9], np.zeros(p.shape[1])])).T
        P.append(xyz[:, :2]); V.append(v[:, :2]); O.append(np.repeat(t[None, :2], len(xyz), 0))
    if not P:
        return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros((0, 2))
    return np.concatenate(P), np.concatenate(V), np.concatenate(O)


def _sample(idx):
    info = G["infos"][idx]
    tok = info["token"]
    fold, tobjs = G["teacher"][tok]
    R, t = T.lidar2global(info)
    boxes = np.asarray(info["gt_boxes"], float); names = np.asarray(info["gt_names"]); vel = np.asarray(info["gt_velocity"], float)
    npts = np.asarray(info["num_lidar_pts"]); nrad = np.asarray(info["num_radar_pts"])
    F = np.asarray(info["gt_agent_fut_trajs"], float); FM = np.asarray(info["gt_agent_fut_masks"])
    r_all = np.hypot(boxes[:, 0], boxes[:, 1]) if len(boxes) else np.zeros(0)
    isdet = np.isin(names, T.DET)
    cand = np.where(isdet & (npts >= 1) & (r_all <= T.CAND_R))[0]
    zero_pt = np.where(isdet & (npts < 1) & (r_all <= T.CAND_R + 2))[0]
    gp = boxes[cand, :2]; gn = names[cand]
    # 교사 칸
    tp = np.array([[o["lat"], o["lon"]] for o in tobjs], float).reshape(-1, 2)
    tn = [o["name"] for o in tobjs]
    m2 = T.greedy_class(tp, tn, gp, gn, T.GATE)
    m4 = T.greedy_class(tp, tn, gp, gn, T.GATE2)
    inv2 = {j: i for i, j in m2.items()}; inv4 = {j: i for i, j in m4.items()}
    label_idx = set(G["label"].get(tok, []))
    # LiDAR
    pts = np.fromfile(os.path.join(T.ROOT, info["lidar_path"]), dtype=np.float32).reshape(-1, 5)[:, :3].astype(np.float64)
    # 레이더
    rp, rv, ro = _radar_points(G["radar"][tok])
    # 모델 짝(전역 BEV)
    gglob = (np.concatenate([boxes[cand, :3]], 0) @ R.T + t)[:, :2] if len(cand) else np.zeros((0, 2))
    model_m = {}
    for run in T.RUNS:
        pr = G["preds"][run].get(tok)
        model_m[run] = (T.match_model(pr, gglob, gn), pr)
    scene = info["scene_token"]; cond = G["cond"][scene]
    gt_rows = []
    for jj, j in enumerate(cand):
        b = boxes[j]
        row = dict(token=tok, scene=scene, cond=cond, fold=fold, gidx=int(j), inst=int(info["instance_inds"][j]),
                   name=str(names[j]), x=b[0], y=b[1], z=b[2], l=b[3], w=b[4], h=b[5], yaw=b[6],
                   r_gt=float(np.hypot(b[0], b[1])), n_lidar=int(npts[j]), n_radar_info=int(nrad[j]),
                   vx=vel[j, 0], vy=vel[j, 1], in_label8=int(j) in label_idx)
        cum = F[j].cumsum(0)
        row["fut_ok"] = bool((FM[j, :6] == 1).all())
        for k, h in zip((1, 2, 3), (1, 3, 5)):
            row[f"dx{k}"], row[f"dy{k}"] = (cum[h, 0], cum[h, 1]) if row["fut_ok"] else (np.nan, np.nan)
        m = T.inbox_mask(pts, b)
        q = pts[m, :2]
        row["n_lidar_box"] = int(m.sum())
        if len(q):
            rr = np.hypot(q[:, 0], q[:, 1])
            row["r_lidar_min"] = float(rr.min()); cen = q.mean(0); row["r_lidar_cen"] = float(np.hypot(*cen))
        else:
            row["r_lidar_min"] = row["r_lidar_cen"] = np.nan
        # 레이더
        if len(rp):
            mr = T.inbox_mask(np.concatenate([rp, np.zeros((len(rp), 1))], 1), b, pad=T.RADAR_PAD, use_z=False)
        else:
            mr = np.zeros(0, bool)
        row["n_radar"] = int(mr.sum())
        if mr.sum():
            d = rp[mr] - ro[mr]; u = d / np.linalg.norm(d, axis=1, keepdims=True)
            vr = (rv[mr] * u).sum(1)
            # 시선 성분 검사용: 측정 벡터와 시선의 |cos|
            nv = np.linalg.norm(rv[mr], axis=1)
            cosu = np.where(nv > 0.05, np.abs((rv[mr] * u).sum(1)) / np.maximum(nv, 1e-9), np.nan)
            um = u.mean(0); um = um / np.linalg.norm(um)
            row.update(radar_vr=float(np.median(vr)), radar_ux=float(um[0]), radar_uy=float(um[1]),
                       radar_los_cos=float(np.nanmedian(cosu)) if np.isfinite(cosu).any() else np.nan)
        else:
            row.update(radar_vr=np.nan, radar_ux=np.nan, radar_uy=np.nan, radar_los_cos=np.nan)
        # 교사(2 m 짝 = t_, 4 m 민감도 짝 = t4_)
        for tag, inv in (("t", inv2), ("t4", inv4)):
            i = inv.get(jj)
            row[f"{tag}_idx"] = -1 if i is None else i
            if i is None:
                continue
            o = tobjs[i]
            row.update({f"{tag}_x": o["lat"], f"{tag}_y": o["lon"], f"{tag}_l": o["length"], f"{tag}_w": o["width"],
                        f"{tag}_heading": o["heading"], f"{tag}_motion": o["motion"], f"{tag}_vsec": o["vel_sector"],
                        f"{tag}_speed": o["speed"] if o["speed"] is not None else np.nan})
            for k in range(3):
                f = o["fut"][k]
                row[f"{tag}_dx{k+1}"], row[f"{tag}_dy{k+1}"] = (f[0], f[1]) if f is not None else (np.nan, np.nan)
        # 모델
        for run in T.RUNS:
            mm, pr = model_m[run]
            i = mm.get(jj)
            if i is None:
                row[f"{run}_ok"] = False
                continue
            pl = (pr["xyz"][i] - t) @ R
            vl = np.array([pr["vel"][i, 0], pr["vel"][i, 1], 0.0]) @ R
            row.update({f"{run}_ok": True, f"{run}_x": pl[0], f"{run}_y": pl[1], f"{run}_vx": vl[0], f"{run}_vy": vl[1],
                        f"{run}_score": float(pr["score"][i])})
        gt_rows.append(row)
    # 교사 칸 표(짝 못 한 원인)
    t_rows = []
    allp = boxes[:, :2] if len(boxes) else np.zeros((0, 2))
    for i, o in enumerate(tobjs):
        p = tp[i]
        rr = dict(token=tok, scene=scene, cond=cond, fold=fold, slot=i, name=o["name"], x=p[0], y=p[1],
                  r_t=float(np.hypot(*p)), motion=o["motion"], speed=o["speed"], matched2=i in m2, matched4=i in m4)
        if i in m2:
            rr["reason"] = "matched"
        else:
            d_c = np.linalg.norm(gp - p, axis=1) if len(gp) else np.zeros(0)
            same = (gn == o["name"]) if len(gp) else np.zeros(0, bool)
            used = set(m2.values())
            free_same = np.array([s and (jj not in used) for jj, s in enumerate(same)], bool) if len(gp) else same
            dz = np.linalg.norm(boxes[zero_pt, :2] - p, axis=1) if len(zero_pt) else np.zeros(0)
            if len(gp) and same.any() and (d_c[same] <= T.GATE).any() and not (d_c[free_same] <= T.GATE).any():
                rr["reason"] = "dup_same_class"           # 같은 클래스 GT 가 2 m 안이지만 다른 교사 칸이 먼저 짝
            elif len(gp) and same.any() and (d_c[same] <= T.GATE2).any():
                rr["reason"] = "loc_2to4m"
            elif len(gp) and (d_c <= T.GATE).any():
                rr["reason"] = "class_confusion"
            elif len(dz) and (dz <= T.GATE).any():
                rr["reason"] = "zero_lidar_gt"
            else:
                rr["reason"] = "no_gt_nearby"
        t_rows.append(rr)
    return gt_rows, t_rows, dict(token=tok, n_teacher=len(tobjs), n_cand=len(cand), n_label=len(label_idx),
                                 n_vel_nan=int((~np.isfinite(vel[cand]).all(1)).sum()) if len(cand) else 0,
                                 n_radar_pts=int(len(rp)), n_lidar_pts=int(len(pts)))


def build_radar_index(infos):
    from nuscenes.nuscenes import NuScenes
    from pyquaternion import Quaternion
    nusc = NuScenes(version="v1.0-trainval", dataroot=T.NUSC_ROOT, verbose=False)
    out, cond = {}, {}
    for s in nusc.scene:
        cond[s["token"]] = T.condition(s["description"])
    for info in infos:
        R_l2g, t_l2g = T.lidar2global(info)
        smp = nusc.get("sample", info["token"])
        lst = []
        for ch in T.RADARS:
            sd = nusc.get("sample_data", smp["data"][ch])
            cs = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
            ep = nusc.get("ego_pose", sd["ego_pose_token"])
            Rc = Quaternion(cs["rotation"]).rotation_matrix; tc = np.array(cs["translation"])
            Re = Quaternion(ep["rotation"]).rotation_matrix; te = np.array(ep["translation"])
            Rg = Re @ Rc; tg = Re @ tc + te                    # 레이더 → 전역
            R = R_l2g.T @ Rg; t = R_l2g.T @ (tg - t_l2g)       # 레이더 → 라이다(키프레임)
            lst.append((os.path.join(T.NUSC_ROOT, sd["filename"]), R, t, R))
        out[info["token"]] = lst
    return out, cond


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["preds", "objects"])
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(PRED_DIR, exist_ok=True)
    if a.stage == "preds":
        with Pool(a.jobs) as p:
            for run, msg in p.imap_unordered(_one_run, T.RUNS):
                print(run, msg, flush=True)
        return
    t0 = time.time()
    infos = pickle.load(open(T.INFO_VAL, "rb"))["infos"]
    if a.limit:
        infos = infos[:a.limit]
    teacher = T.load_teacher_val()
    missing = [i["token"] for i in infos if i["token"] not in teacher]
    if missing:
        raise RuntimeError(f"교사 답 없는 val 표본 {len(missing)}")
    label = T.load_label_val()
    radar, cond = build_radar_index(infos)
    print(f"색인 {time.time() - t0:.0f}s", flush=True)
    preds = {}
    for run in T.RUNS:
        d = pickle.load(open(os.path.join(PRED_DIR, f"{run}.pkl"), "rb"))
        if d["n_samples"] != 6019:
            raise RuntimeError(f"{run}: 표본 수 {d['n_samples']}")
        preds[run] = d["preds"]
    state = dict(infos=infos, teacher=teacher, label=label, radar=radar, cond=cond, preds=preds)
    gt_rows, t_rows, s_rows = [], [], []
    with Pool(a.jobs, initializer=_init, initargs=(state,)) as p:
        for n, (g, tr, s) in enumerate(p.imap(_sample, range(len(infos)), chunksize=8)):
            gt_rows += g; t_rows += tr; s_rows.append(s)
            if n % 500 == 0:
                print(n, f"{time.time() - t0:.0f}s", flush=True)
    import pandas as pd
    sfx = f"_lim{a.limit}" if a.limit else ""
    pd.DataFrame(gt_rows).to_pickle(os.path.join(T.OUT_DIR, f"gt_table{sfx}.pkl"))
    pd.DataFrame(t_rows).to_pickle(os.path.join(T.OUT_DIR, f"teacher_table{sfx}.pkl"))
    pd.DataFrame(s_rows).to_pickle(os.path.join(T.OUT_DIR, f"sample_table{sfx}.pkl"))
    print("완료", len(gt_rows), len(t_rows), f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
