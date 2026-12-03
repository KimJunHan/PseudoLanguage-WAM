# 수정(2026-12-03): 교사 v4 정확도 판정 — 새 파일(CPU). 규칙 = docs/teacher_v4_prereg_20261203.md §2–§3(고정).
"""v4 생성 답 vs 같은 프레임 현 교사 캐시 답. GT·LiDAR·레이더 측정 = ablation-2(exist_geom._frame) 와 같은 식(그 모듈의 함수·상수 재사용).
  python tools/teacher_v4/score_v4.py --gen <v4 jsonl> --split train|val --tag pilotA_E1000 [--tokens <json>]
출력 results/teacher_v4_20261203/judge_<tag>.json"""
import argparse
import json
import os
import pickle
import re
import sys
from multiprocessing import Pool

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for p in ("tools/teacher_geometry_sensors", "tools/vla_teacher", "tools/ablation_teacher_2fold", "tools/teacher_v4"):
    sys.path.insert(0, os.path.join(ROOT, p))
import tg_common as T  # noqa: E402
import build_table as BT  # noqa: E402
import common_v2 as C2  # noqa: E402
import exist_geom as EG  # noqa: E402
from check_teacher_gt_v4 import MORE_OBJ, MORE_EMPTY, TRK  # noqa: E402

OUT = os.path.join(ROOT, "results/teacher_v4_20261203")
DT = 1.0
SEC_INV = {v: k for k, v in C2.SEC_TOK.items()}
CLS_INV = {v: k for k, v in C2.CLS_TOK.items()}
G = {}


def v_of_motion(o):
    if o["motion"] == "moving" and o.get("vel_sector") is not None and o.get("speed") is not None:
        return T.sec_unit(o["vel_sector"]) * float(o["speed"])
    if o["motion"] == "static":
        return np.zeros(2)
    return None


def parse_current(text):
    try:
        objs = C2.parse_answer(text)["objects"]
    except Exception:
        return [], 1
    return [dict(name=o["name"], x=float(o["lat"]), y=float(o["lon"]), v=v_of_motion(o), v_dir=v_of_motion(o), rng=None) for o in objs], 0


def _slots(body, rx, n, empty=None):
    out, pos = [], 0
    for _ in range(n):
        m = rx.match(body, pos)
        if m is None:
            if empty is not None and body.startswith(empty, pos):
                out.append(None); pos += len(empty); continue
            raise ValueError
        out.append(m); pos = m.end()
    if pos != len(body):
        raise ValueError
    return out


def parse_v4(text, K=24):
    """반환 (물체, 실패 표시 dict). 앞 4 줄 실패 = 물체 0(사전 등록 §3). More/Range/Track 줄 실패 = 그 줄만 없음으로(실패 수 보고)."""
    fail = dict(v2=0, more=0, track=0, range=0)
    L = text.split("\n")
    try:
        base = C2.parse_answer("\n".join(L[:4]))["objects"]
    except Exception:
        fail["v2"] = 1
        return [], fail
    objs = [dict(name=o["name"], x=float(o["lat"]), y=float(o["lon"]), v_dir=v_of_motion(o), slot=i) for i, o in enumerate(base)]
    try:
        if not L[4].startswith("More: "):
            raise ValueError
        for k, m in enumerate(_slots(L[4][6:], MORE_OBJ, K - 8, MORE_EMPTY)):
            if m is None:
                continue
            mot = m.group(8)
            o = dict(name=CLS_INV[m.group(1)], x=float(m.group(3)), y=float(m.group(4)), slot=8 + k)
            if mot is None:
                o["v_dir"] = None
            elif mot == "<static>":
                o["v_dir"] = np.zeros(2)
            else:
                o["v_dir"] = T.sec_unit(SEC_INV[mot]) * float(m.group(9))
            objs.append(o)
    except Exception:
        fail["more"] = 1
    trk = rng = None
    try:
        if not L[6].startswith("Track: <_>"):
            raise ValueError
        trk = _slots(L[6][10:], TRK, K)
    except Exception:
        fail["track"] = 1
    try:
        from check_teacher_gt_v4 import RNG
        if not L[5].startswith("Range: "):
            raise ValueError
        rng = _slots(L[5][7:], RNG, K)
    except Exception:
        fail["range"] = 1
    for o in objs:
        o["v"] = o["v_dir"]
        if trk is not None and trk[o["slot"]].group(1) is not None:
            o["v"] = np.array([float(trk[o["slot"]].group(1)), float(trk[o["slot"]].group(2))]) / DT
        o["rng"] = float(rng[o["slot"]].group(1)) if (rng is not None and rng[o["slot"]].group(1) is not None) else None
    return objs, fail


def _frame(k):
    info, srcs = G["items"][k]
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
    out = dict(token=tok, scene=scene, n_gt=int(len(cand)), src={})
    for s, (objs, fail) in srcs.items():
        tp = np.array([[o["x"], o["y"]] for o in objs], float).reshape(-1, 2)
        M = EG.greedy_cls(tp, [o["name"] for o in objs], gp, gn, 2.0)
        pairs = {}
        for i, jj in M.items():
            o = objs[i]; d = meas[jj]
            vr = float(o["v"] @ d["u"]) if ("u" in d and o["v"] is not None) else np.nan
            vr_dir = float(o["v_dir"] @ d["u"]) if ("u" in d and o.get("v_dir") is not None) else np.nan
            pairs[int(cand[jj])] = dict(r_rep=float(np.hypot(*tp[i])), r_L_med=d.get("r_L_med", np.nan), r_L_near=d.get("r_L_near", np.nan),
                                        rng=o.get("rng"), vr=vr, vr_dir=vr_dir, vr_radar=d.get("vr_radar", np.nan), moving=bool(gmov[jj]),
                                        r_gt=float(r_all[cand[jj]]))
        out["src"][s] = dict(n_pred=len(objs), n_tp=len(M), fail=fail, pairs=pairs)
    return out


def boot(scenes, num, den, n=1000, seed=20261203):
    us, inv = np.unique(scenes, return_inverse=True)
    sn = np.bincount(inv, weights=num, minlength=len(us)); sd = np.bincount(inv, weights=den, minlength=len(us))
    rng = np.random.default_rng(seed); idx = rng.integers(0, len(us), size=(n, len(us)))
    return sn[idx].sum(1) / np.maximum(sd[idx].sum(1), 1e-9), float(sn.sum() / max(sd.sum(), 1e-9))


def ci(a):
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", required=True)
    ap.add_argument("--split", choices=["train", "val"], required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--jobs", type=int, default=32)
    a = ap.parse_args()
    gen = {}
    for line in open(a.gen):
        e = json.loads(line); gen[e["token"]] = e
    cache = {}
    for t in "AB":
        for line in open(os.path.join(ROOT, f"data/nuscenes/laq_cache/_index/teacher_{t}.jsonl")):
            k = line.find('"token": "'); tk = line[k + 10:k + 42]
            if tk in gen:
                e = json.loads(line); cache[tk] = (e["teacher"], e["gen_text"])
    miss = [t for t in gen if t not in cache]
    if miss:
        raise SystemExit(f"현 교사 캐시 답 없는 표본 {len(miss)}")
    infos = pickle.load(open(os.path.join(ROOT, f"data/infos/nuscenes_infos_{a.split}.pkl"), "rb"))["infos"]  # 프로젝트 생성 pkl
    infos = [i for i in infos if i["token"] in gen]
    from nuscenes.nuscenes import NuScenes
    from pyquaternion import Quaternion
    nusc = NuScenes(version="v1.0-trainval", dataroot=T.NUSC_ROOT, verbose=False)
    items, radar, fmt = [], {}, dict(n=0, hit_max=0, v2_fail=0, more_fail=0, track_fail=0, range_fail=0, cur_fail=0)
    for info in infos:
        tk = info["token"]; e = gen[tk]
        o4, f4 = parse_v4(e["gen_text"]); oc, fc = parse_current(cache[tk][1])
        fmt["n"] += 1; fmt["hit_max"] += int(e.get("hit_max", False)); fmt["cur_fail"] += fc
        for k in ("v2", "more", "track", "range"):
            fmt[f"{k}_fail"] += f4[k]
        items.append((info, {"v4": (o4, f4), "cur": (oc, fc)}))
        R_l2g, t_l2g = T.lidar2global(info)
        smp = nusc.get("sample", tk); lst = []
        for ch in T.RADARS:
            sd = nusc.get("sample_data", smp["data"][ch])
            cs = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"]); ep = nusc.get("ego_pose", sd["ego_pose_token"])
            Rc = Quaternion(cs["rotation"]).rotation_matrix; tc = np.array(cs["translation"])
            Re = Quaternion(ep["rotation"]).rotation_matrix; te = np.array(ep["translation"])
            Rg = Re @ Rc; tg_ = Re @ tc + te
            R = R_l2g.T @ Rg; t = R_l2g.T @ (tg_ - t_l2g)
            lst.append((os.path.join(T.NUSC_ROOT, sd["filename"]), R, t, R))
        radar[tk] = lst
    G.update(items=items, radar=radar)
    with Pool(a.jobs) as p:
        F = p.map(_frame, range(len(items)), chunksize=4)
    sc = np.array([f["scene"] for f in F])
    res = dict(tag=a.tag, split=a.split, n_frames=len(F), format=fmt, prereg_sha=open(os.path.join(OUT, "PREREG.sha256")).read().split()[0])
    # E 존재
    E = {}
    for s in ("cur", "v4"):
        rb, rv = boot(sc, np.array([f["src"][s]["n_tp"] for f in F]), np.array([f["n_gt"] for f in F]))
        pb, pv = boot(sc, np.array([f["src"][s]["n_tp"] for f in F]), np.array([f["src"][s]["n_pred"] for f in F]))
        E[s] = dict(recall=rv, recall_ci=ci(rb), precision=pv, precision_ci=ci(pb), _rb=rb, _pb=pb)
    dR = E["v4"]["_rb"] - E["cur"]["_rb"]; dP = E["v4"]["_pb"] - E["cur"]["_pb"]
    res["E"] = {s: {k: v for k, v in E[s].items() if not k.startswith("_")} for s in E}
    res["E"]["d_recall"] = dict(delta=E["v4"]["recall"] - E["cur"]["recall"], ci=ci(dR))
    res["E"]["d_precision"] = dict(delta=E["v4"]["precision"] - E["cur"]["precision"], ci=ci(dP))
    # D 거리, S 속도: 두 교사 모두 짝인 같은 GT
    rows = []
    for f in F:
        a4, ac = f["src"]["v4"]["pairs"], f["src"]["cur"]["pairs"]
        for j in set(a4) & set(ac):
            rows.append((f["scene"], a4[j], ac[j]))
    def paired(key_fn):
        s, d4, dc = [], [], []
        for scn, p4, pc in rows:
            x4, xc = key_fn(p4), key_fn(pc)
            if np.isfinite(x4) and np.isfinite(xc):
                s.append(scn); d4.append(x4); dc.append(xc)
        s = np.array(s); d4 = np.array(d4); dc = np.array(dc)
        if len(s) == 0:
            return dict(n=0)
        bb, _ = boot(s, d4 - dc, np.ones(len(s)))
        return dict(n=int(len(s)), mae_v4=float(d4.mean()), mae_cur=float(dc.mean()), delta=float((d4 - dc).mean()), ci=ci(bb))
    res["D"] = paired(lambda p: abs(p["r_rep"] - p["r_L_med"]))
    res["S"] = paired(lambda p: abs(p["vr"] - p["vr_radar"]))
    res["report"] = dict(
        S_moving=paired(lambda p: abs(p["vr"] - p["vr_radar"]) if p["moving"] else np.nan),
        S_static=paired(lambda p: abs(p["vr"] - p["vr_radar"]) if not p["moving"] else np.nan),
        S_v4_motion_field=paired(lambda p: abs((p["vr_dir"] if "vr_dir" in p else np.nan) - p["vr_radar"])),
        range_v4_vs_Lnear=float(np.nanmean([abs(p4["rng"] - p4["r_L_near"]) for _, p4, _ in rows if p4.get("rng") is not None])) if rows else None,
        center_v4_vs_Lnear=float(np.nanmean([abs(p4["r_rep"] - p4["r_L_near"]) for _, p4, _ in rows])) if rows else None,
        recall_by_band={s: {f"{lo}-{hi}": None for lo, hi in ((0, 20), (20, 30), (30, 50))} for s in ("cur", "v4")})
    # 거리 구간별 재현율(보고)
    for s in ("cur", "v4"):
        for lo, hi in ((0, 20), (20, 30), (30, 50)):
            num = den = 0
            for f, (info, _) in zip(F, items):
                b = np.asarray(info["gt_boxes"], float)
                if len(b) == 0:
                    continue
                r = np.hypot(b[:, 0], b[:, 1]); nm = np.asarray(info["gt_names"])
                ok = np.isin(nm, T.DET) & ((np.asarray(info["num_lidar_pts"]) + np.asarray(info["num_radar_pts"])) >= 1) & (r <= EG.MAX_R) & (r >= lo) & (r < hi)
                den += int(ok.sum()); num += sum(1 for j in f["src"][s]["pairs"] if ok[j])
            res["report"]["recall_by_band"][s][f"{lo}-{hi}"] = num / max(den, 1)
    imp = dict(E=res["E"]["d_recall"]["delta"] > 0 and res["E"]["d_recall"]["ci"][0] > 0,
               D=res["D"].get("n", 0) > 0 and res["D"]["delta"] < 0 and res["D"]["ci"][1] < 0,
               S=res["S"].get("n", 0) > 0 and res["S"]["delta"] < 0 and res["S"]["ci"][1] < 0)
    NI = res["E"]["d_precision"]["ci"][0] >= -0.02
    F0 = fmt["hit_max"] / max(fmt["n"], 1) <= 0.01 and fmt["v2_fail"] / max(fmt["n"], 1) <= 0.02
    res["verdict"] = dict(improved=imp, NI_precision=bool(NI), F0_format_ok=bool(F0), n_improved=int(sum(imp.values())),
                          PASS=bool(NI and sum(imp.values()) >= 2))
    json.dump(res, open(os.path.join(OUT, f"judge_{a.tag}.json"), "w"), indent=1, default=float)
    print(json.dumps(res["verdict"]), json.dumps(res["E"]["d_recall"]), json.dumps(res["D"]), json.dumps(res["S"]))


if __name__ == "__main__":
    main()
