# 수정(2026-12-03): 새 파일 — ablation 실험 2 표에 카메라 학생 행 추가(사용자 "교사가 학생보다 좋은지").
"""exist_geom.py 와 같은 val 프레임·GT 후보·짝·센서 측정 규칙으로 학생 검출(results_nusc.json, 전역 좌표)을 LiDAR 좌표로 옮겨 채점.
점수 문턱별로 다시 짝짓는다(문턱 목록 THS). 출력 = 같은 폴더의 자체 산출물 eg_student_pred.pkl / eg_student_gt.pkl / eg_student_pair.pkl.
  python tools/ablation_teacher_2fold/student_eg.py --res results/eval_prevfinal_m0_ema_det_sel_scenereset/results_nusc.json --jobs 32
"""
import argparse
import json
import os
import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from pyquaternion import Quaternion

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/teacher_geometry_sensors"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import tg_common as T  # noqa: E402
import build_table as BT  # noqa: E402
from exist_geom import greedy_cls, GATES, MAX_R, OUT  # noqa: E402

THS = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95)  # 수정: 교사 재현율(0.10)에 닿도록 높은 문턱 추가
G = {}


def _init(state):
    G.update(state)


def _frame(k):
    info, dets = G["items"][k]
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
    cand = np.where(np.isin(names, T.DET) & ((npl + npr) >= 1) & (r_all <= MAX_R))[0]
    gp = boxes[cand, :2]; gn = names[cand]
    gmov = np.array([bool(np.isfinite(vel[j]).all() and np.hypot(*vel[j]) >= T.MOVE_TH) for j in cand], bool)
    meas = {}
    for jj, j in enumerate(cand):
        b = boxes[j]
        m = T.inbox_mask(ng, b, pad=0.0, use_z=True)
        q = ng[m, :2]
        d = dict(n_l=int(m.sum()))
        if len(q) >= 3:
            d["r_L_med"] = float(np.median(np.hypot(q[:, 0], q[:, 1])))
        mr = T.inbox_mask(np.concatenate([rp, np.zeros((len(rp), 1))], 1), b, pad=T.RADAR_PAD, use_z=False) if len(rp) else np.zeros(0, bool)
        d["n_r"] = int(mr.sum())
        if mr.sum():
            dd = rp[mr] - ro[mr]; u = dd / np.linalg.norm(dd, axis=1, keepdims=True)
            um = u.mean(0); um = um / np.linalg.norm(um)
            d["u"] = um; d["vr_radar"] = float(np.median((rv[mr] * u).sum(1)))
        meas[jj] = d
    # 학생 검출: 전역 → LiDAR 좌표(위치·속도)
    R, t = T.lidar2global(info)
    if dets:
        xyz = (np.array([d["translation"] for d in dets]) - t) @ R          # = R.T @ (g - t)
        v3 = np.concatenate([np.array([d["velocity"] for d in dets], float), np.zeros((len(dets), 1))], 1) @ R
        sc = np.array([d["detection_score"] for d in dets]); nm = np.array([d["detection_name"] for d in dets])
    else:
        xyz = np.zeros((0, 3)); v3 = np.zeros((0, 3)); sc = np.zeros(0); nm = np.array([], str)
    P, Gr, Pa = [], [], []
    for th in THS:
        keep = np.where((sc >= th) & (np.hypot(xyz[:, 0], xyz[:, 1]) <= MAX_R + 4))[0]   # 50 m + 최대 짝 반경
        tp = xyz[keep, :2]; tn = list(nm[keep]); vv = v3[keep, :2]
        M = {g: greedy_cls(tp, tn, gp, gn, g) for g in GATES}
        Mag = greedy_cls(tp, tn, gp, gn, 2.0, class_aware=False)
        inv = {g: {j: i for i, j in M[g].items()} for g in GATES}
        for i in range(len(keep)):
            sp = float(np.hypot(*vv[i]))
            row = dict(th=th, token=tok, scene=scene, name=tn[i], r_rep=float(np.hypot(*tp[i])), score=float(sc[keep[i]]),
                       motion="moving" if sp >= T.MOVE_TH else "static")
            for g in GATES:
                row[f"tp{g:.0f}"] = i in M[g]
            row["ag_gt_name"] = str(gn[Mag[i]]) if i in Mag else None
            P.append(row)
        for jj, j in enumerate(cand):
            row = dict(th=th, token=tok, scene=scene, name=str(gn[jj]), r_gt=float(r_all[j]), moving=bool(gmov[jj]))
            for g in GATES:
                row[f"cov{g:.0f}"] = jj in inv[g]
            Gr.append(row)
        for i, jj in M[2.0].items():
            j = cand[jj]; d = meas[jj]
            Pa.append(dict(th=th, token=tok, scene=scene, name=tn[i], r_rep=float(np.hypot(*tp[i])), r_gt=float(r_all[j]),
                           moving=bool(gmov[jj]), n_l=d["n_l"], n_r=d["n_r"], r_L_med=d.get("r_L_med", np.nan),
                           vr_radar=d.get("vr_radar", np.nan), vr_rep=float(vv[i] @ d["u"]) if "u" in d else np.nan))
    return P, Gr, Pa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", required=True)
    ap.add_argument("--jobs", type=int, default=32)
    ap.add_argument("--tag", required=True, help="행 이름(파일 접미사): cam, cam_radar, cam_lidar …")
    a = ap.parse_args()
    t0 = time.time()
    res = json.load(open(a.res))["results"]          # 프로젝트 자체 평가 산출 json
    from nuscenes.nuscenes import NuScenes
    nusc = NuScenes(version="v1.0-trainval", dataroot=T.NUSC_ROOT, verbose=False)
    infos = pickle.load(open(T.INFO_VAL, "rb"))["infos"]   # 프로젝트 자체 생성 infos
    if len(res) != len(infos) or set(res) != {i["token"] for i in infos}:
        raise SystemExit(f"학생 결과 표본 {len(res)} 이 val infos {len(infos)} 와 다르다")
    items, radar = [], {}
    for info in infos:
        items.append((info, res[info["token"]]))
        R_l2g, t_l2g = T.lidar2global(info)
        smp = nusc.get("sample", info["token"]); lst = []
        for ch in T.RADARS:
            sd = nusc.get("sample_data", smp["data"][ch])
            cs = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"]); ep = nusc.get("ego_pose", sd["ego_pose_token"])
            Rc = Quaternion(cs["rotation"]).rotation_matrix; tc = np.array(cs["translation"])
            Re = Quaternion(ep["rotation"]).rotation_matrix; te = np.array(ep["translation"])
            Rg = Re @ Rc; tg_ = Re @ tc + te
            Rr = R_l2g.T @ Rg; tr = R_l2g.T @ (tg_ - t_l2g)
            lst.append((os.path.join(T.NUSC_ROOT, sd["filename"]), Rr, tr, Rr))
        radar[info["token"]] = lst
    print(f"색인 {len(items)} {time.time() - t0:.0f}s", flush=True)
    P, Gr, Pa = [], [], []
    with Pool(a.jobs, initializer=_init, initargs=(dict(items=items, radar=radar),)) as p:
        for x, y, z in p.imap(_frame, range(len(items)), chunksize=8):
            P += x; Gr += y; Pa += z
    import pandas as pd
    pd.DataFrame(P).to_pickle(OUT / f"eg_student_{a.tag}_pred.pkl")
    pd.DataFrame(Gr).to_pickle(OUT / f"eg_student_{a.tag}_gt.pkl")
    pd.DataFrame(Pa).to_pickle(OUT / f"eg_student_{a.tag}_pair.pkl")
    json.dump(dict(res=a.res, tag=a.tag, thresholds=THS), open(OUT / f"eg_student_{a.tag}_meta.json", "w"))
    print("완료", len(P), len(Gr), len(Pa), f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
