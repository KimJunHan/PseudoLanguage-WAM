# 수정(2026-12-03): 교사 v4 설계 근거 측정 — 새 파일, CPU 전용, train 만(val 미사용).
"""(a) 물체 칸 상한 K 별 재현율 상한(GT 정의 = ablation-2: 10 클래스·LiDAR+레이더 점 ≥ 1·≤ 50 m), 순위 = v2 중요도 키(common_v3.ranked_candidates).
(b) 거리 기준(상자 중심 vs 가장 가까운 면) vs LiDAR 상자 안 비지면 점 BEV 거리 중앙값 — ablation frames.json 의 train 2,000 프레임(LiDAR 파일 읽음).
(c) 과거 프레임(0.5/1.0/1.5 s) 유무·같은 instance 비율(train 전체), 위치 잡음이 있을 때 변위 차분 속도 오차(모의, 잡음 = ablation 교사 짝 위치 오차 분포 train).
출력 results/teacher_v4_20261203/measure_gt_v4.json"""
import json
import math
import os
import pickle
import sys
from multiprocessing import Pool

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools/vla_teacher")); sys.path.insert(0, os.path.join(ROOT, "tools/vla_teacher_v3"))
sys.path.insert(0, os.path.join(ROOT, "tools/teacher_geometry_sensors")); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_v2 as C  # noqa: E402
import common_v3 as C3  # noqa: E402
import tg_common as T  # noqa: E402
import geom_v4 as GV  # noqa: E402

OUT = os.path.join(ROOT, "results/teacher_v4_20261203")
KS = (8, 12, 16, 20, 24, 32)
BANDS = ((0, 10), (10, 20), (20, 30), (30, 50))
G = {}


def v0_of(info, past):
    es = np.asarray(info["ego_status"], np.float64)
    if C.can_available(es):
        return C.ego_speed_from_status(es)
    p = past[0]
    if p is None:
        return 0.0
    d = np.linalg.norm(np.asarray(info["ego2global_translation"][:2]) - np.asarray(p["ego2global_translation"][:2]))
    return float(d / max((info["timestamp"] - p["timestamp"]) * 1e-6, 1e-3))


def gt_def(info):
    b = np.asarray(info["gt_boxes"], np.float64); n = np.asarray(info["gt_names"])
    npl = np.asarray(info["num_lidar_pts"]); npr = np.asarray(info["num_radar_pts"])
    if len(b) == 0:
        return np.zeros(0, int)
    r = np.hypot(b[:, 0], b[:, 1])
    return np.nonzero(np.isin(n, T.DET) & ((npl + npr) >= 1) & (r <= 50.0))[0]


def _rank(k):
    info = G["infos"][k]; past = G["past"][info["token"]]
    rows, _ = C3.ranked_candidates(info, v0_of(info, past))
    order = [r["box_index"] for r in rows]
    cand = gt_def(info)
    b = np.asarray(info["gt_boxes"], np.float64)
    r = np.hypot(b[cand, 0], b[cand, 1]) if len(cand) else np.zeros(0)
    pos = {j: i for i, j in enumerate(order)}
    rk = np.array([pos.get(int(j), 10 ** 6) for j in cand])
    # 거리순 순위(비교용)
    dist_order = sorted(order, key=lambda j: math.hypot(b[j, 0], b[j, 1]))
    pos_d = {j: i for i, j in enumerate(dist_order)}
    rkd = np.array([pos_d.get(int(j), 10 ** 6) for j in cand])
    # 과거 프레임·instance
    pa = []
    for m, p in enumerate(past):
        if p is None:
            pa.append((False, 0, 0))
            continue
        pin = set(int(x) for x in p["instance_inds"])
        sel = order[:24]
        pa.append((True, sum(int(info["instance_inds"][j]) in pin for j in sel), len(sel)))
    return dict(r=r, rk=rk, rkd=rkd, n_rows=len(order), past=pa)


def _range(tok):
    info = G["by"][tok]
    pts = np.fromfile(os.path.join(ROOT, info["lidar_path"]), dtype=np.float32).reshape(-1, 5)[:, :3].astype(np.float64)
    rr = np.hypot(pts[:, 0], pts[:, 1])
    gsel = (rr > 3) & (rr < 20) & (pts[:, 2] < -1.0)
    zg = float(np.median(pts[gsel, 2])) if gsel.sum() > 50 else -1.84
    ng = pts[pts[:, 2] > zg + 0.3]
    b = np.asarray(info["gt_boxes"], np.float64); n = np.asarray(info["gt_names"])
    out = []
    for j in gt_def(info):
        m = T.inbox_mask(ng, b[j], pad=0.0, use_z=True)
        if m.sum() < 3:
            continue
        q = np.hypot(ng[m, 0], ng[m, 1])
        out.append((str(n[j]), float(np.hypot(b[j, 0], b[j, 1])), GV.surface_range(b[j]), float(np.median(q)), float(np.percentile(q, 5)),
                    info["scene_token"]))
    return out


def main():
    infos = pickle.load(open(os.path.join(ROOT, "data/infos/nuscenes_infos_train.pkl"), "rb"))["infos"]
    past = GV.past_index(infos)
    G.update(infos=infos, past=past, by={i["token"]: i for i in infos})
    res = {}
    with Pool(32, initializer=None) as pool:
        R = pool.map(_rank, range(len(infos)), chunksize=64)
    r = np.concatenate([x["r"] for x in R]); rk = np.concatenate([x["rk"] for x in R]); rkd = np.concatenate([x["rkd"] for x in R])
    ceil = {}
    for K in KS:
        d = dict(all=float((rk < K).mean()), dist_order=float((rkd < K).mean()))
        for lo, hi in BANDS:
            s = (r >= lo) & (r < hi)
            d[f"{lo}-{hi}"] = float((rk[s] < K).mean()); d[f"{lo}-{hi}_distorder"] = float((rkd[s] < K).mean())
        ceil[K] = d
    nr = np.array([x["n_rows"] for x in R])
    res["recall_ceiling"] = dict(n_samples=len(infos), n_gt=int(len(r)), per_K=ceil,
                                 cand_per_sample=dict(mean=float(nr.mean()), p50=float(np.median(nr)), p90=float(np.percentile(nr, 90)),
                                                      frac_gt_8=float((nr > 8).mean()), frac_gt_16=float((nr > 16).mean()), frac_gt_24=float((nr > 24).mean())))
    pa = {}
    for m, dt in enumerate((0.5, 1.0, 1.5)):
        av = np.array([x["past"][m][0] for x in R]); hit = sum(x["past"][m][1] for x in R); tot = sum(x["past"][m][2] for x in R if x["past"][m][0])
        pa[str(dt)] = dict(frame_available=float(av.mean()), top24_instance_present=float(hit / max(tot, 1)))
    res["past_frames"] = pa
    # (b) 거리 기준 — train 2,000 프레임
    fr = json.load(open(os.path.join(ROOT, "results/ablation_teacher_2fold_20261203/frames.json")))["frames"]
    toks = [f["token"] for f in fr if f["token"] in G["by"]]
    with Pool(32) as pool:
        RR = pool.map(_range, toks, chunksize=8)
    rows = [x for y in RR for x in y]
    nm = np.array([x[0] for x in rows]); rc = np.array([x[1] for x in rows]); rs = np.array([x[2] for x in rows])
    lm = np.array([x[3] for x in rows]); ln = np.array([x[4] for x in rows])
    def blk(s):
        return dict(n=int(s.sum()), center_vs_Lmed_mae=float(np.abs(rc[s] - lm[s]).mean()), center_vs_Lmed_bias=float((rc[s] - lm[s]).mean()),
                    surface_vs_Lmed_mae=float(np.abs(rs[s] - lm[s]).mean()), surface_vs_Lmed_bias=float((rs[s] - lm[s]).mean()),
                    surface_vs_Lnear_mae=float(np.abs(rs[s] - ln[s]).mean()), center_vs_Lnear_mae=float(np.abs(rc[s] - ln[s]).mean()))
    rd = dict(all=blk(np.ones(len(rows), bool)))
    for c in sorted(set(nm)):
        rd[c] = blk(nm == c)
    for lo, hi in BANDS:
        rd[f"{lo}-{hi}"] = blk((rc >= lo) & (rc < hi))
    res["range_definition"] = dict(frames=len(toks), **rd)
    # (c) 변위 차분 속도 모의: v = (p_t − p_{t−dt})/dt, 두 위치에 독립 잡음(ablation train 교사 짝 BEV 위치 오차의 경험분포, 방향 균일)
    import pandas as pd
    P = pd.read_pickle(os.path.join(ROOT, "results/ablation_teacher_2fold_20261203/eg_pair.pkl"))
    e = P[(P.split == "train") & (P.src == "teacher")].pos_err.dropna().values
    rng = np.random.default_rng(20261203)
    sim = {}
    for dt in (0.5, 1.0, 1.5):
        for rho in (0.0, 0.5):   # rho = 두 시각 위치 오차 상관(같은 교사·같은 깊이 편향이면 일부 상쇄)
            n = 200000
            a1 = rng.choice(e, n); th1 = rng.uniform(0, 2 * np.pi, n)
            a2 = rng.choice(e, n); th2 = rng.uniform(0, 2 * np.pi, n)
            e1 = np.stack([a1 * np.cos(th1), a1 * np.sin(th1)], 1); e2i = np.stack([a2 * np.cos(th2), a2 * np.sin(th2)], 1)
            e2 = rho * e1 + math.sqrt(1 - rho ** 2) * e2i
            ve = np.linalg.norm(e1 - e2, axis=1) / dt
            sim[f"dt{dt}_rho{rho}"] = dict(mean_abs_vel_err=float(ve.mean()), median=float(np.median(ve)))
    res["track_speed_sim"] = dict(pos_err_train_mean=float(e.mean()), pos_err_train_median=float(np.median(e)), n=int(len(e)), sim=sim)
    json.dump(res, open(os.path.join(OUT, "measure_gt_v4.json"), "w"), indent=1)
    print(json.dumps(res, indent=1)[:6000])


if __name__ == "__main__":
    main()
