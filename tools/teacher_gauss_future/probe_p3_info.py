# 신규(2026-12-02): TGF-P3 필요조건 점검(판정 아님, 보류 175 장면 = train 분할만) — 교사 Gaussian 장이 학생 검출의 속도·중심 오차를
#   고칠 정보를 갖는가? B 모델(525 장면 학습) 보류 장면 예측의 TP(점수 ≥ 0.3, 같은 클래스 2 m 짝)마다
#   교사 칸(같은 클래스 2 m 안 최근접)이 있으면 교사 속도·위치, 그리고 장면 2 겹 교차 적합으로 맞춘 최적 혼합
#   v' = v_s + a·(v_t − v_s)(클래스 무관 a 1 개, 이동 판정 칸·정지 판정 칸 따로)의 OOF 오차를 학생 그대로·섞은 교사와 비교.
#   혼합조차 이득이 없으면 MFR(같은 정보를 비선형으로 쓰는 보정기)도 이득 가능성이 낮다.
import json, os, pickle, sys, hashlib
import numpy as np

GEOM = os.environ.get("TGF_TEACHER_GEOM", "data/nuscenes/laq_cache/geom/teacher_geom_calib_20261201.npz")   # 교체 가능


def fold(s):
    return int(hashlib.md5(s.encode()).hexdigest(), 16) % 2


def main(res_pkl, out):
    sys.path.insert(0, "."); sys.path.insert(0, "tools/nusc_teacher_rerank")
    import head as RH
    g = dict(np.load(GEOM, allow_pickle=True)); det = json.loads(str(g["meta"]))["det_classes"]
    pos = {t: i for i, t in enumerate(g["tokens"])}
    infos = pickle.load(open("results/nusc_trainsub/stride4/nuscenes_infos_train_s4.pkl", "rb"))["infos"]
    R = pickle.load(open(res_pkl, "rb")); assert len(R) == len(infos)
    scene = np.array([x["scene_token"] for x in infos])
    donor = RH.shuffle_rows(scene, np.arange(len(infos)), seed=0)
    assert (scene[donor] != scene).all()
    rec = {k: [] for k in ("T", "S")}
    for arm in ("T", "S"):
        for i, x in enumerate(infos):
            b = R[i]["img_bbox"]; sc = b["scores_3d"].numpy(); bx = b["boxes_3d"].numpy(); lb = b["labels_3d"].numpy()
            keep = sc >= 0.3
            if not keep.any() or len(x["gt_boxes"]) == 0:
                continue
            bx, lb = bx[keep], lb[keep]
            gi = pos[infos[donor[i]]["token"] if arm == "S" else x["token"]]
            tv, txy, tc, tval = g["obj_vel_text"][gi], g["obj_xy_cal"][gi], g["obj_cls"][gi], g["obj_valid"][gi]
            gxy = x["gt_boxes"][:, :2]; gn = x["gt_names"]; gv = x["gt_velocity"]
            D = np.linalg.norm(bx[:, None, :2] - gxy[None], axis=-1)
            for p in range(len(bx)):
                same = gn == det[lb[p]]
                if not same.any():
                    continue
                j = np.where(same)[0][D[p, same].argmin()]
                if D[p, j] > 2.0 or not np.isfinite(gv[j]).all():
                    continue
                dt = np.linalg.norm(txy - bx[p, :2], axis=-1); dt[~tval | (tc != lb[p])] = np.inf
                k = int(dt.argmin()); has = np.isfinite(dt[k]) and dt[k] < 2.0
                rec[arm].append((fold(x["scene_token"]), bx[p, 7], bx[p, 8], gv[j, 0], gv[j, 1],
                                 tv[k, 0] if has else np.nan, tv[k, 1] if has else np.nan, float(has),
                                 bx[p, 0], bx[p, 1], gxy[j, 0], gxy[j, 1], txy[k, 0] if has else np.nan, txy[k, 1] if has else np.nan))
    out_d = {}
    for arm in ("T", "S"):
        a = np.array(rec[arm]); f = a[:, 0].astype(int); vs = a[:, 1:3]; vg = a[:, 3:5]; vt = np.nan_to_num(a[:, 5:7]); has = a[:, 7] > 0
        xs = a[:, 8:10]; xg = a[:, 10:12]; xt = np.nan_to_num(a[:, 12:14])
        mov_t = np.linalg.norm(vt, axis=-1) > 0
        res = dict(n=int(len(a)), frac_with_teacher=float(has.mean()))
        for nm, (s_, g_, t_) in dict(vel=(vs, vg, vt), ctr=(xs, xg, xt)).items():
            e0 = np.linalg.norm(s_ - g_, axis=-1); e1 = np.zeros_like(e0)
            alphas = {}
            for k in range(2):
                for grp, gm in (("mov", mov_t), ("stat", ~mov_t)):
                    tr = (f != k) & has & gm; te = (f == k) & has & gm
                    best = min(np.linspace(0, 1, 21), key=lambda al: np.linalg.norm(s_[tr] + al * (t_[tr] - s_[tr]) - g_[tr], axis=-1).mean())
                    alphas[f"f{k}_{grp}"] = float(best)
                    e1[te] = np.linalg.norm(s_[te] + best * (t_[te] - s_[te]) - g_[te], axis=-1)
            e1[~has] = e0[~has]
            res[nm] = dict(student=float(e0.mean()), oof_blend=float(e1.mean()), gain=float(e0.mean() - e1.mean()),
                           student_on_teacher_rows=float(e0[has].mean()), teacher_only_on_rows=float(np.linalg.norm(t_[has] - g_[has], axis=-1).mean()),
                           alphas=alphas)
        out_d[arm] = res
    json.dump(out_d, open(out, "w"), indent=1)
    print(json.dumps(out_d, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
