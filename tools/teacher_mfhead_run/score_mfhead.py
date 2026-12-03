# 수정(2026-12-03): 교사 mfhead 채점 — score_v4h.py 사본(v4H 파일 무수정). 규칙 = docs/teacher_mfhead_prereg_20261203.md(고정).
#   v4H 와 다른 점: 출력 폴더, 관문 속도 항목 = 이동 물체(GT |v| ≥ MOVE_TH) 시선 속도 MAE(사용자 지시), 학생 3 종(카메라·레이더 토큰·LiDAR 토큰)
#   보고, 각 출처 자기 짝 MAE(own) 보고, 이동 속도 MAE ≤ 0.44 / ≤ 0.30 m/s 도달 여부 보고. 측정 함수(_frame·짝·부트스트랩)는 그대로.
"""GT 후보·짝(클래스 일치 2 m 탐욕)·LiDAR 거리·레이더 시선 속도 측정 = ablation-2 / score_v4 와 같은 식(그 모듈 함수·상수 재사용).
두 방식:
  --mode tau   : hold-out(train 쪽) 머리 출력으로 점수 문턱 τ = F1@2 m 최대(격자 0.05..0.95, 0.05 간격) 선택 → tau_<tag>.json
  --mode judge : 머리(점수 ≥ τ) vs 현 교사 캐시 답(같은 프레임), [val 이면] 카메라 학생(results_nusc.json, 문턱 격자) 도 같은 측정.
출력 results/teacher_v4h_20261203/judge_<tag>.json"""
import argparse
import json
import os
import pickle
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for p in ("tools/teacher_geometry_sensors", "tools/vla_teacher", "tools/ablation_teacher_2fold", "tools/teacher_v4"):
    sys.path.insert(0, os.path.join(ROOT, p))
import tg_common as T  # noqa: E402
import build_table as BT  # noqa: E402
import exist_geom as EG  # noqa: E402
import score_v4 as SC  # noqa: E402

OUT = os.path.join(ROOT, "results/teacher_mfhead_20261203")   # 수정(2026-12-03)
CLASSES = ["car", "truck", "construction_vehicle", "bus", "trailer", "barrier", "motorcycle", "bicycle", "pedestrian", "traffic_cone"]
TAU_GRID = [round(0.05 * k, 2) for k in range(1, 20)]
STU_TH = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95)   # student_eg.THS
G = {}


def head_objs(d, tau):
    k = np.where((d["score"] >= tau) & (np.hypot(d["x"], d["y"]) <= EG.MAX_R + 4))[0]
    return [dict(name=CLASSES[int(d["cls"][i])], x=float(d["x"][i]), y=float(d["y"][i]), score=float(d["score"][i]),
                 v=np.array([d["vx"][i], d["vy"][i]], float), v_dir=np.array([d["vx"][i], d["vy"][i]], float),
                 r_dist=float(d["r_c"][i]), rng=float(d["r_near"][i]), v_los=float(d["v_rad"][i]), speed=float(d["speed"][i]))
            for i in k]


def student_objs(dets, info, th):
    R, t = T.lidar2global(info)
    out = []
    for d in dets:
        if d["detection_score"] < th:
            continue
        xyz = (np.asarray(d["translation"]) - t) @ R
        if np.hypot(xyz[0], xyz[1]) > EG.MAX_R + 4:
            continue
        v = (np.array([d["velocity"][0], d["velocity"][1], 0.0]) @ R)[:2]
        out.append(dict(name=d["detection_name"], x=float(xyz[0]), y=float(xyz[1]), v=v, v_dir=v))
    return out


def _gt_only(k):
    info, srcs = G["items"][k]
    boxes = np.asarray(info["gt_boxes"], float); names = np.asarray(info["gt_names"])
    npl = np.asarray(info["num_lidar_pts"]); npr = np.asarray(info["num_radar_pts"])
    r_all = np.hypot(boxes[:, 0], boxes[:, 1]) if len(boxes) else np.zeros(0)
    cand = np.where(np.isin(names, T.DET) & ((npl + npr) >= 1) & (r_all <= EG.MAX_R))[0]
    res = {}
    for s, objs in srcs.items():
        tp = np.array([[o["x"], o["y"]] for o in objs], float).reshape(-1, 2)
        res[s] = (len(objs), len(EG.greedy_cls(tp, [o["name"] for o in objs], boxes[cand, :2], names[cand], 2.0)), len(cand))
    return info["scene_token"], res


def _frame(k):
    info, srcs = G["items"][k]
    tok = info["token"]
    pts = np.fromfile(os.path.join(T.ROOT, info["lidar_path"]), dtype=np.float32).reshape(-1, 5)[:, :3].astype(np.float64)
    rr = np.hypot(pts[:, 0], pts[:, 1])
    gsel = (rr > 3) & (rr < 20) & (pts[:, 2] < -1.0)
    zg = float(np.median(pts[gsel, 2])) if gsel.sum() > 50 else -1.84
    ng = pts[(pts[:, 2] > zg + 0.3)]
    rp, rv, ro = BT._radar_points(G["radar"][tok])
    boxes = np.asarray(info["gt_boxes"], float); names = np.asarray(info["gt_names"]); vel = np.asarray(info["gt_velocity"], float)
    npl = np.asarray(info["num_lidar_pts"]); npr = np.asarray(info["num_radar_pts"])
    r_all = np.hypot(boxes[:, 0], boxes[:, 1]) if len(boxes) else np.zeros(0)
    cand = np.where(np.isin(names, T.DET) & ((npl + npr) >= 1) & (r_all <= EG.MAX_R))[0]
    gp = boxes[cand, :2]; gn = names[cand]
    gmov = np.array([bool(np.isfinite(vel[j]).all() and np.hypot(*vel[j]) >= T.MOVE_TH) for j in cand], bool)
    meas = {}
    for jj, j in enumerate(cand):
        m = T.inbox_mask(ng, boxes[j], pad=0.0, use_z=True)
        q = ng[m, :2]; d = {}
        if len(q) >= 3:
            rq = np.hypot(q[:, 0], q[:, 1]); d["r_L_med"] = float(np.median(rq)); d["r_L_near"] = float(np.percentile(rq, 5))
        mr = T.inbox_mask(np.concatenate([rp, np.zeros((len(rp), 1))], 1), boxes[j], pad=T.RADAR_PAD, use_z=False) if len(rp) else np.zeros(0, bool)
        if mr.sum():
            dd = rp[mr] - ro[mr]; u = dd / np.linalg.norm(dd, axis=1, keepdims=True)
            um = u.mean(0); um = um / np.linalg.norm(um); d["u"] = um; d["vr_radar"] = float(np.median((rv[mr] * u).sum(1)))
        meas[jj] = d
    out = dict(token=tok, scene=info["scene_token"], n_gt=int(len(cand)), src={})
    for s, objs in srcs.items():
        tp = np.array([[o["x"], o["y"]] for o in objs], float).reshape(-1, 2)
        M = EG.greedy_cls(tp, [o["name"] for o in objs], gp, gn, 2.0)
        pairs = {}
        for i, jj in M.items():
            o = objs[i]; d = meas[jj]
            vr = float(o["v"] @ d["u"]) if ("u" in d and o.get("v") is not None) else np.nan
            pairs[int(cand[jj])] = dict(r_rep=float(np.hypot(*tp[i])), r_dist=o.get("r_dist", float(np.hypot(*tp[i]))),
                                        r_L_med=d.get("r_L_med", np.nan), r_L_near=d.get("r_L_near", np.nan), rng=o.get("rng"),
                                        vr=vr, v_los=o.get("v_los", np.nan), vr_radar=d.get("vr_radar", np.nan),
                                        moving=bool(gmov[jj]), small=bool(boxes[cand[jj], 3] * boxes[cand[jj], 4] < 4.0),
                                        r_gt=float(r_all[cand[jj]]))
        out["src"][s] = dict(n_pred=len(objs), n_tp=len(M), pairs=pairs)
    return out


def ci(a):
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def radar_list(infos):
    from nuscenes.nuscenes import NuScenes
    from pyquaternion import Quaternion
    nusc = NuScenes(version="v1.0-trainval", dataroot=T.NUSC_ROOT, verbose=False)
    radar = {}
    for info in infos:
        R_l2g, t_l2g = T.lidar2global(info)
        smp = nusc.get("sample", info["token"]); lst = []
        for ch in T.RADARS:
            sd = nusc.get("sample_data", smp["data"][ch])
            cs = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"]); ep = nusc.get("ego_pose", sd["ego_pose_token"])
            Rc = Quaternion(cs["rotation"]).rotation_matrix; tc = np.array(cs["translation"])
            Re = Quaternion(ep["rotation"]).rotation_matrix; te = np.array(ep["translation"])
            Rg = Re @ Rc; tg_ = Re @ tc + te
            R = R_l2g.T @ Rg; t = R_l2g.T @ (tg_ - t_l2g)
            lst.append((os.path.join(T.NUSC_ROOT, sd["filename"]), R, t, R))
        radar[info["token"]] = lst
    return radar


def exist(F, s):
    sc = np.array([f["scene"] for f in F])
    rb, rv = SC.boot(sc, np.array([f["src"][s]["n_tp"] for f in F]), np.array([f["n_gt"] for f in F]))
    pb, pv = SC.boot(sc, np.array([f["src"][s]["n_tp"] for f in F]), np.array([f["src"][s]["n_pred"] for f in F]))
    return dict(recall=rv, recall_ci=ci(rb), precision=pv, precision_ci=ci(pb), per_frame=float(np.mean([f["src"][s]["n_pred"] for f in F]))), rb, pb


def paired(F, a, b, fa, fb, cond=lambda p: True):
    s, xa, xb = [], [], []
    for f in F:
        pa, pb = f["src"][a]["pairs"], f["src"][b]["pairs"]
        for j in set(pa) & set(pb):
            if not cond(pa[j]):
                continue
            va, vb = fa(pa[j]), fb(pb[j])
            if va is not None and vb is not None and np.isfinite(va) and np.isfinite(vb):
                s.append(f["scene"]); xa.append(va); xb.append(vb)
    if not s:
        return dict(n=0)
    s = np.array(s); xa = np.array(xa); xb = np.array(xb)
    bb, _ = SC.boot(s, xa - xb, np.ones(len(s)))
    return dict(n=int(len(s)), mae_a=float(xa.mean()), mae_b=float(xb.mean()), delta=float((xa - xb).mean()), ci=ci(bb))


def own(F, a, fa, cond=lambda p: True):
    s, x = [], []
    for f in F:
        for p in f["src"][a]["pairs"].values():
            if cond(p):
                v = fa(p)
                if v is not None and np.isfinite(v):
                    s.append(f["scene"]); x.append(v)
    if not s:
        return dict(n=0)
    bb, m = SC.boot(np.array(s), np.array(x), np.ones(len(s)))
    return dict(n=len(s), mae=m, ci=ci(bb))


D_CUR = lambda p: abs(p["r_rep"] - p["r_L_med"])          # noqa: E731  텍스트 교사·학생 거리 = |보고 중심|
D_HEAD = lambda p: abs(p["r_dist"] - p["r_L_med"])        # noqa: E731  머리 거리 = 전용 거리 머리 r_center(사전 등록 주 지표)
D_CTR = lambda p: abs(p["r_rep"] - p["r_L_med"])          # noqa: E731
D_NEAR = lambda p: abs(p["rng"] - p["r_L_near"]) if p.get("rng") is not None else np.nan  # noqa: E731
S_V = lambda p: abs(p["vr"] - p["vr_radar"])              # noqa: E731  속도 벡터 · 레이더 시선 단위(텍스트 교사·학생과 같은 정의, 주 지표)
S_LOS = lambda p: abs(p["v_los"] - p["vr_radar"])         # noqa: E731


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["tau", "judge"], required=True)
    ap.add_argument("--head", required=True, help="infer_head_v4h 산출 pkl")
    ap.add_argument("--split", choices=["train", "val"], required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--tau_json", nargs="*", default=[], help="judge: τ 파일(교사별) — 표본 token → 교사는 --teacher_of 로")
    ap.add_argument("--teacher_of", default=None, help="judge: json {token: 'A'|'B'} (없으면 τ 파일 하나)")
    ap.add_argument("--student", nargs="*", default=[], help="수정(2026-12-03): judge·val: tag=results_nusc.json 경로(ROOT 기준), 보고 전용")
    ap.add_argument("--jobs", type=int, default=32)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    H = pickle.load(open(a.head, "rb"))   # infer_head_v4h 자체 산출(신뢰 경로)
    infos = pickle.load(open(os.path.join(ROOT, f"data/infos/nuscenes_infos_{a.split}.pkl"), "rb"))["infos"]  # 프로젝트 생성 pkl
    infos = [i for i in infos if i["token"] in H]
    if len(infos) != len(H):
        raise SystemExit("머리 출력 token 이 infos 에 없다")
    if a.mode == "tau":
        items = [(i, {f"t{t:.2f}": head_objs(H[i["token"]], t) for t in TAU_GRID}) for i in infos]
        G.update(items=items)
        with Pool(a.jobs) as p:
            R = p.map(_gt_only, range(len(items)), chunksize=8)
        rows = []
        for t in TAU_GRID:
            k = f"t{t:.2f}"
            npred = sum(r[1][k][0] for r in R); ntp = sum(r[1][k][1] for r in R); ngt = sum(r[1][k][2] for r in R)
            P = ntp / max(npred, 1); Rr = ntp / max(ngt, 1)
            rows.append(dict(tau=t, P=P, R=Rr, F1=2 * P * Rr / max(P + Rr, 1e-9), per_frame=npred / len(R)))
        best = max(rows, key=lambda r: r["F1"])
        json.dump(dict(tag=a.tag, rule="F1@2m 최대(hold-out, train 쪽)", tau=best["tau"], best=best, grid=rows, n_frames=len(R)),
                  open(os.path.join(OUT, f"tau_{a.tag}.json"), "w"), indent=1)
        print(json.dumps(best))
        return
    taus = [json.load(open(p)) for p in a.tau_json]
    if a.teacher_of:
        tof = json.load(open(a.teacher_of))
        tmap = {t["tag"][-1]: t["tau"] for t in taus}   # 태그 끝 글자 = 교사(A|B)
        tau_of = lambda tk: tmap[tof[tk]]   # noqa: E731
    else:
        if len(taus) != 1:
            raise SystemExit("--teacher_of 없으면 τ 파일 하나")
        tau_of = lambda tk: taus[0]["tau"]   # noqa: E731
    cache = {}
    for t in "AB":
        for line in open(os.path.join(ROOT, f"data/nuscenes/laq_cache/_index/teacher_{t}.jsonl")):
            k = line.find('"token": "'); tk = line[k + 10:k + 42]
            if tk in H:
                e = json.loads(line); cache[tk] = e["gen_text"]
    if len(cache) != len(H):
        raise SystemExit("현 교사 캐시 답 없는 표본")
    # 수정(2026-12-03): 학생 3 종(보고 전용) — --student tag=path ...
    stus = {}
    for kv in a.student:
        tg, pth = kv.split("=", 1)
        stus[tg] = json.load(open(os.path.join(ROOT, pth)))["results"]
    items = []
    for i in infos:
        tk = i["token"]
        srcs = {"head": head_objs(H[tk], tau_of(tk)), "cur": SC.parse_current(cache[tk])[0]}
        for tg, stu in stus.items():
            for th in STU_TH:
                srcs[f"{tg}@{th:.2f}"] = student_objs(stu[tk], i, th)
        items.append((i, srcs))
    G.update(items=items, radar=radar_list(infos))
    with Pool(a.jobs) as p:
        F = p.map(_frame, range(len(items)), chunksize=4)
    res = dict(tag=a.tag, split=a.split, n_frames=len(F), prereg_sha=open(os.path.join(OUT, "PREREG.sha256")).read().split()[0])
    E, RB, PB = {}, {}, {}
    for s in F[0]["src"]:
        E[s], RB[s], PB[s] = exist(F, s)
    res["E"] = E
    res["E_head_vs_cur"] = dict(d_recall=dict(delta=E["head"]["recall"] - E["cur"]["recall"], ci=ci(RB["head"] - RB["cur"])),
                               d_precision=dict(delta=E["head"]["precision"] - E["cur"]["precision"], ci=ci(PB["head"] - PB["cur"])))
    MOV = lambda p: p["moving"]          # noqa: E731
    STA = lambda p: not p["moving"]      # noqa: E731
    res["D"] = paired(F, "head", "cur", D_HEAD, D_CUR)
    res["S_moving"] = paired(F, "head", "cur", S_V, S_V, cond=MOV)     # 관문 속도 항목
    res["report_vs_cur"] = dict(
        D_center=paired(F, "head", "cur", D_CTR, D_CUR),
        D_small=paired(F, "head", "cur", D_HEAD, D_CUR, cond=lambda p: p["small"]),
        S_all=paired(F, "head", "cur", S_V, S_V), S_static=paired(F, "head", "cur", S_V, S_V, cond=STA),
        S_los_head_moving=paired(F, "head", "cur", S_LOS, S_V, cond=MOV),
        head_near_vs_Lnear=own(F, "head", D_NEAR))
    imp = dict(E=res["E_head_vs_cur"]["d_recall"]["delta"] > 0 and res["E_head_vs_cur"]["d_recall"]["ci"][0] > 0,
               D=res["D"].get("n", 0) > 0 and res["D"]["delta"] < 0 and res["D"]["ci"][1] < 0,
               S=res["S_moving"].get("n", 0) > 0 and res["S_moving"]["delta"] < 0 and res["S_moving"]["ci"][1] < 0)
    NI = res["E_head_vs_cur"]["d_precision"]["ci"][0] >= -0.02
    res["verdict_head"] = dict(improved=imp, NI_precision=bool(NI), n_improved=int(sum(imp.values())), PASS=bool(NI and sum(imp.values()) >= 2))
    # 보고: 출처별 자기 짝 MAE(거리 = 머리는 거리 머리 r_c, 나머지는 보고 중심 거리)
    def own_all(s):
        fd = D_HEAD if s == "head" else D_CUR
        return dict(E=E[s], D=own(F, s, fd), D_small=own(F, s, fd, cond=lambda p: p["small"]),
                    S_moving=own(F, s, S_V, cond=MOV), S_static=own(F, s, S_V, cond=STA))
    rows = {"head": own_all("head"), "cur": own_all("cur")}
    cmp_ = {}
    for tg in stus:
        eq = min(STU_TH, key=lambda th: abs(E[f"{tg}@{th:.2f}"]["recall"] - E["head"]["recall"]))
        for th in sorted({eq, 0.30}):
            s = f"{tg}@{th:.2f}"
            rows[s] = own_all(s)
            cmp_[s] = dict(equal_recall=bool(th == eq),
                           d_recall_head_minus=dict(delta=E["head"]["recall"] - E[s]["recall"], ci=ci(RB["head"] - RB[s])),
                           d_precision_head_minus=dict(delta=E["head"]["precision"] - E[s]["precision"], ci=ci(PB["head"] - PB[s])),
                           D=paired(F, "head", s, D_HEAD, D_CUR), D_small=paired(F, "head", s, D_HEAD, D_CUR, cond=lambda p: p["small"]),
                           S_moving=paired(F, "head", s, S_V, S_V, cond=MOV), S_static=paired(F, "head", s, S_V, S_V, cond=STA))
    res["own_rows"] = rows
    res["paired_vs_students"] = cmp_
    hm = rows["head"]["S_moving"].get("mae", float("nan"))
    res["fusion_targets"] = dict(head_moving_speed_mae=hm, le_0_44=bool(hm <= 0.44), le_0_30=bool(hm <= 0.30))
    json.dump(res, open(os.path.join(OUT, f"judge_{a.tag}.json"), "w"), indent=1, default=float)
    print(json.dumps(res["verdict_head"]), json.dumps(res["E_head_vs_cur"]), json.dumps(res["D"]), json.dumps(res["S_moving"]),
          json.dumps(res["fusion_targets"]))


if __name__ == "__main__":
    main()
