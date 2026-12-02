# 수정(2026-12-02): 사용자 지시 "교사 3D 공간 인지 개선" — 새 파일(CPU 진단). 기존 코드·캐시는 읽기만.
"""v2 교사(merged_fold{A,B}_qa) 탐욕 답의 오류 원천 분해 — train 만, 관문 집합 E 장면 제외.

입력: data/nuscenes/laq_cache/_index/teacher_{A,B}.jsonl (fold 밖 생성: 교사 A → train.B, 교사 B → train.A),
      data/infos/nuscenes_infos_train.pkl. val 은 읽지 않는다.
분해:
  - 놓침: 후보 GT(10 클래스·LiDAR≥1·57 m) 중 짝 없음 → (a) 라벨 8 칸 밖(형식 상한) / (b) 라벨 안인데 놓침
        → (b1) 같은 클래스 교사 물체 2–4 m(위치 오차) / (b2) 다른 클래스 2 m 안(클래스 혼동) / (b3) 근처 없음(진짜 놓침).
  - 거짓 양성: 짝 없는 교사 물체 → 같은 클래스 GT 2–4 m / 4–8 m / 다른 클래스 GT 2 m 안 / 후보 밖 GT(LiDAR 0·57 m 밖) 2 m 안 / 8 m 안 GT 없음(환각).
  - 위치 오차(2 m 짝·4 m 짝): 반경(깊이) 부호·절대, 접선(방위) 오차 — 거리 구간·카메라·클래스별.
  - 진행방위(8 구간) 정확도·180° 뒤집힘, 크기(길이·폭), 운동(정지/이동) 균형정확도, 이동 물체 속력·방향 오차.
"""
import argparse
import json
import os
import pickle
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools/teacher_geom_accuracy"))
sys.path.insert(0, os.path.join(ROOT, "tools/vla_teacher"))
import tga_common as G  # noqa: E402
import common_v2 as C2  # noqa: E402
from common import sector, bearing_xy  # noqa: E402

CAMS = ["CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_FRONT_LEFT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT"]
SECS = ["front", "front-right", "right", "back-right", "back", "back-left", "left", "front-left"]
BINS = [(0, 10), (10, 20), (20, 30), (30, 40), (40, 57)]


def cam_of(info, p):
    """lidar 좌표 점 p(3,) → 영상 안에 들고 가장 중심에 가까운 카메라 이름(없으면 None)."""
    best, bd = None, 1e9
    for c in CAMS:
        ci = info["cams"][c]
        R = np.asarray(ci["sensor2lidar_rotation"]); t = np.asarray(ci["sensor2lidar_translation"])
        q = R.T @ (p - t)
        if q[2] <= 0.1:
            continue
        K = np.asarray(ci["cam_intrinsic"]); u = K @ q; u = u[:2] / u[2]
        if 0 <= u[0] < 1600 and 0 <= u[1] < 900:
            d = abs(u[0] - 800)
            if d < bd:
                best, bd = c, d
    return best


def bin_of(r):
    for lo, hi in BINS:
        if lo <= r < hi:
            return f"{lo}-{hi}"
    return "57+"


def sec_dist(a, b):
    i, j = SECS.index(a), SECS.index(b)
    d = abs(i - j)
    return min(d, 8 - d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "results/teacher_spatial_improve_20261202/diag_v2_teacher_train_nonE.json"))
    ap.add_argument("--max_samples", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    infos = G.load_infos(); by = {i["token"]: i for i in infos}
    sets = G.load_sets(); E = set(sets["E"])
    E_scenes = {by[t]["scene_token"] for t in E}
    recs = []
    for f in ("teacher_A.jsonl", "teacher_B.jsonl"):
        for line in open(os.path.join(ROOT, "data/nuscenes/laq_cache/_index", f)):
            r = json.loads(line)
            if not r["part"].startswith("train"):
                continue
            if r["scene_token"] in E_scenes:
                continue
            recs.append(r)
    recs.sort(key=lambda r: r["token"])
    if a.max_samples:
        recs = recs[:a.max_samples]
    toks = [r["token"] for r in recs]
    lab8 = G.label8(toks)
    miss, fp, pairs, cnt = [], [], [], dict(n_samples=len(recs), n_teacher=0, n_cand=0, parse_fail=0)
    for r in recs:
        info = by[r["token"]]
        try:
            P = C2.parse_answer(r["gen_text"])["objects"]
        except ValueError:
            cnt["parse_fail"] += 1; continue
        objs = G.v2_objects(P)
        gb = np.asarray(info["gt_boxes"]); gn = np.asarray(info["gt_names"]); gv = np.asarray(info["gt_velocity"])
        npts = np.asarray(info["num_lidar_pts"])
        cand, p2 = G.match_sample(info, objs, 2.0)
        _, p4 = G.match_sample(info, objs, 4.0)
        inv2 = {j: i for i, j in p2.items()}
        l8 = set(lab8.get(r["token"], []))
        cnt["n_teacher"] += len(objs); cnt["n_cand"] += len(cand)
        tp = np.array([[o["x"], o["y"]] for o in objs]) if objs else np.zeros((0, 2))
        tn = np.array([o["cls"] for o in objs])
        for j in cand:
            rG = float(np.hypot(gb[j, 0], gb[j, 1])); cam = cam_of(info, gb[j, :3])
            if j in inv2:
                i = inv2[j]; o = objs[i]; po = P[i]
                rT = float(np.hypot(o["x"], o["y"]))
                u = gb[j, :2] / max(rG, 1e-6); tang = np.array([-u[1], u[0]])
                dv = np.array([o["x"], o["y"]]) - gb[j, :2]
                gh = None if gn[j] == "traffic_cone" else sector(bearing_xy(np.cos(gb[j, 6]), np.sin(gb[j, 6])))
                vg = gv[j] if j < len(gv) else np.array([np.nan, np.nan])
                pairs.append(dict(cls=str(gn[j]), bin=bin_of(rG), cam=cam, rG=rG, dr=rT - rG, dt=float(dv @ tang),
                                  dl=float(po["length"] - gb[j, 3]) if po.get("length") is not None else np.nan,
                                  dw=float(po["width"] - gb[j, 4]) if po.get("width") is not None else np.nan,
                                  head_ok=None if (gh is None or po.get("heading") is None) else int(sec_dist(gh, po["heading"])),
                                  vgx=float(vg[0]), vgy=float(vg[1]),
                                  tmov=o["moving"], tvx=np.nan if o["v"] is None else o["v"][0], tvy=np.nan if o["v"] is None else o["v"][1]))
                continue
            if j not in l8:
                kind = "outside_label8"
            else:
                same = (tn == gn[j]) if len(tn) else np.zeros(0, bool)
                d = np.linalg.norm(tp - gb[j, :2], axis=1) if len(tp) else np.zeros(0)
                # 그 교사 물체가 이미 다른 GT 와 2 m 짝이어도 '근처에 말함' 으로 센다(위치·중복 구분은 FP 쪽)
                if len(d) and (same & (d < 4.0)).any():
                    kind = "label8_loc_2to4m"
                elif len(d) and ((~same) & (d < 2.0)).any():
                    kind = "label8_class_confusion"
                elif len(d) and (same & (d < 8.0)).any():
                    kind = "label8_loc_4to8m"
                else:
                    kind = "label8_true_miss"
            miss.append(dict(cls=str(gn[j]), bin=bin_of(rG), cam=cam, kind=kind, in8=j in l8))
        cset = set(cand.tolist())
        for i, o in enumerate(objs):
            if i in p2:
                continue
            rT = float(np.hypot(o["x"], o["y"]))
            if len(gb):
                d = np.linalg.norm(gb[:, :2] - np.array([o["x"], o["y"]]), axis=1)
                same = gn == o["cls"]
                cd = np.array([k in cset for k in range(len(gb))])
                if (same & cd & (d < 4)).any():
                    kind = "loc_2to4m"
                elif (same & cd & (d < 8)).any():
                    kind = "loc_4to8m"
                elif ((~same) & (d < 2)).any():
                    kind = "class_confusion"
                elif (same & (~cd) & (d < 2)).any():
                    kind = "matches_noncandidate_gt(lidar0_or_far)"
                elif i in p4 or (same & cd & (d < 4)).any():
                    kind = "loc_2to4m"
                elif (d < 8).any():
                    kind = "near_other_gt_4to8m"
                else:
                    kind = "hallucination_no_gt_8m"
                # 같은 클래스 GT 가 2 m 안에 있으나 짝이 이미 다른 교사 물체 → 중복 출력
                if (same & cd & (d < 2)).any():
                    kind = "duplicate_of_matched"
            else:
                kind = "hallucination_no_gt_8m"
            fdr = fdt = np.nan
            if len(gb) and kind in ("loc_2to4m", "loc_4to8m"):
                # 위치 오차 거짓 양성: 같은 클래스 최근접 후보 GT 기준 반경(깊이)·접선(방위) 오차
                dd = np.where(same & cd, d, np.inf); k = int(np.argmin(dd))
                rg_ = float(np.hypot(gb[k, 0], gb[k, 1])); u = gb[k, :2] / max(rg_, 1e-6)
                fdr = rT - rg_; fdt = float((np.array([o["x"], o["y"]]) - gb[k, :2]) @ np.array([-u[1], u[0]]))
            fp.append(dict(cls=o["cls"], bin=bin_of(rT), kind=kind, dr=fdr, dt=fdt))
    import pandas as pd
    M = pd.DataFrame(miss); F = pd.DataFrame(fp); Pp = pd.DataFrame(pairs)
    out = dict(meta=dict(note="train only, E scenes excluded, v2 teacher greedy answers (cross-fit)", **cnt,
                         n_matched2=int(len(Pp)), n_miss=int(len(M)), n_fp=int(len(F))))
    out["recall_all_2m"] = len(Pp) / max(cnt["n_cand"], 1)
    out["precision_2m"] = 1 - len(F) / max(cnt["n_teacher"], 1)
    # 놓침 분해
    out["miss_kind_share_of_cand"] = (M.kind.value_counts() / cnt["n_cand"]).round(4).to_dict()
    out["miss_kind_by_bin"] = {b: (g.kind.value_counts() / len(g)).round(3).to_dict() for b, g in M.groupby("bin")}
    allc = pd.concat([M.assign(ok=0)[["cls", "bin", "cam", "ok"]], Pp.assign(ok=1)[["cls", "bin", "cam", "ok"]]])
    out["recall_by_bin"] = allc.groupby("bin").ok.agg(["mean", "size"]).round(4).to_dict("index")
    out["recall_by_cam"] = allc.groupby(allc.cam.fillna("none")).ok.agg(["mean", "size"]).round(4).to_dict("index")
    out["recall_by_cls"] = allc.groupby("cls").ok.agg(["mean", "size"]).round(4).to_dict("index")
    lab = M[M.in8]; labp = len(lab) + len(Pp)
    out["label8_recall_2m"] = 1 - len(lab) / max(labp, 1)
    # 거짓 양성 분해
    out["fp_kind_share_of_teacher"] = (F.kind.value_counts() / cnt["n_teacher"]).round(4).to_dict()
    out["fp_rate_by_bin"] = {}
    tb = pd.concat([F.assign(fp=1)[["bin", "fp"]], Pp.assign(fp=0)[["bin", "fp"]]])
    out["fp_rate_by_teacher_range_bin"] = tb.groupby("bin").fp.agg(["mean", "size"]).round(4).to_dict("index")
    out["fp_by_cls"] = F.cls.value_counts().to_dict()
    L = F[F.kind.isin(["loc_2to4m", "loc_4to8m"])]
    out["fp_loc_err"] = {b: dict(n=int(len(g)), dr_abs=round(float(g.dr.abs().mean()), 3), dr_signed=round(float(g.dr.mean()), 3),
                                 dt_abs=round(float(g.dt.abs().mean()), 3),
                                 share_radial=round(float((g.dr ** 2).sum() / ((g.dr ** 2 + g.dt ** 2).sum())), 3),
                                 radial_dominant=round(float((g.dr.abs() > g.dt.abs()).mean()), 3))
                         for b, g in list(L.groupby("bin")) + [("all", L)]}
    # 위치 오차(2 m 짝)
    def st(g):
        return dict(n=int(len(g)), dr_signed=round(float(g.dr.mean()), 3), dr_abs=round(float(g.dr.abs().mean()), 3),
                    dt_abs=round(float(g.dt.abs().mean()), 3), share_radial=round(float((g.dr ** 2).sum() / ((g.dr ** 2 + g.dt ** 2).sum())), 3))
    out["pos_err_all"] = st(Pp)
    out["pos_err_by_bin"] = {b: st(g) for b, g in Pp.groupby("bin")}
    out["pos_err_by_cam"] = {b: st(g) for b, g in Pp.groupby(Pp.cam.fillna("none"))}
    out["pos_err_by_cls"] = {b: st(g) for b, g in Pp.groupby("cls")}
    h = Pp[Pp.head_ok.notna()]
    out["heading"] = dict(n=int(len(h)), acc_exact=round(float((h.head_ok == 0).mean()), 4),
                          within_1_sector=round(float((h.head_ok <= 1).mean()), 4), flip_180=round(float((h.head_ok == 4).mean()), 4),
                          by_cls={c: round(float((g.head_ok == 0).mean()), 3) for c, g in h.groupby("cls")})
    out["size"] = dict(dl_abs=round(float(Pp.dl.abs().mean()), 3), dw_abs=round(float(Pp.dw.abs().mean()), 3))
    v = Pp[np.isfinite(Pp.vgx) & Pp.tmov.notna()].copy()
    v["gmov"] = np.hypot(v.vgx, v.vgy) >= 0.5
    tpr = float(v[v.gmov].tmov.astype(bool).mean()); tnr = float((~v[~v.gmov].tmov.astype(bool)).mean())
    mv = v[v.gmov & v.tmov.astype(bool)]
    gs = np.hypot(mv.vgx, mv.vgy); ts = np.hypot(mv.tvx, mv.tvy)
    ang = np.degrees(np.abs(np.angle(np.exp(1j * (np.arctan2(mv.tvy, mv.tvx) - np.arctan2(mv.vgy, mv.vgx))))))
    vv = v[v.gmov]
    e_all = np.hypot(vv.tvx.fillna(0) - vv.vgx, vv.tvy.fillna(0) - vv.vgy)
    out["motion"] = dict(n=int(len(v)), moving_share=round(float(v.gmov.mean()), 3), tpr_moving=round(tpr, 4), tnr_static=round(tnr, 4),
                         bal_acc=round((tpr + tnr) / 2, 4),
                         both_moving=dict(n=int(len(mv)), speed_abs_err=round(float(np.abs(ts - gs).mean()), 3),
                                          speed_signed=round(float((ts - gs).mean()), 3), gt_speed_mean=round(float(gs.mean()), 3),
                                          dir_err_deg_median=round(float(np.median(ang)), 1), dir_err_deg_mean=round(float(ang.mean()), 1)),
                         ave_gt_moving=round(float(e_all.mean()), 3),
                         ave_gt_moving_zero_baseline=round(float(np.hypot(vv.vgx, vv.vgy).mean()), 3))
    json.dump(out, open(a.out, "w"), indent=1, default=float)
    print(json.dumps(out, indent=1, default=float)[:6000])


if __name__ == "__main__":
    main()
