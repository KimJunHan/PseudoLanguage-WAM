# 수정(2026-12-03): 새 파일 — D0 개방 루프 분석(CPU): results.pkl 에서 (1) 48 모드 횡 다양성(plan_modes = spat_2m, 12 m 끝),
#   (2) L1 이 쓰는 학생 지도 Center 선의 쓸모: GT Center 점(y 5–20 m, |x| < 6 m)이 예측 Center(점수 ≥ 0.3)와 1.5 m 안인 비율(재현),
#   예측 Center 점(같은 창)이 GT Center 와 1.5 m 안인 비율(정밀). 옆 차로(|x| 2.5–5 m) 재현을 따로.
#   (3) 로그의 지표(det mAP/NDS, map mAP, EPA, L2, 충돌)를 함께 모은다.
import json, pickle, re, ast, sys, glob
import numpy as np
R = "/home1/irteam/data-vol1/src/HiP-AD_refactor"


def dense(P, step=0.5):
    P = np.asarray(P, float)
    if len(P) < 2:
        return P
    out = [P[:1]]
    for a, b in zip(P[:-1], P[1:]):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
        out.append(a + (b - a) * (np.arange(1, n + 1)[:, None] / n))
    return np.concatenate(out)


def mind(A, B):
    if len(A) == 0 or len(B) == 0:
        return np.full(len(A), np.inf)
    return np.min(np.linalg.norm(A[:, None] - B[None], axis=-1), axis=1)


def main(evaldir, stride=5):
    res = pickle.load(open(f"{evaldir}/results.pkl", "rb"))
    gt = pickle.load(open(f"{R}/data/infos/b2d_infos_val_map_anno.pkl", "rb"))
    assert len(res) == len(gt)
    lat12, rec, rec_adj, prec, nfr = [], [], [], [], 0
    for i in range(0, len(res), stride):
        o = res[i]["img_bbox"] if "img_bbox" in res[i] else res[i]
        if "plan_modes" in o:
            m = np.asarray(o["plan_modes"]); lat12.append(float(m[:, -1, 0].max() - m[:, -1, 0].min()))
        G = [dense(v["pts"]) for v in gt[i]["vectors"] if v["cls_name"] == "Center"]
        G = np.concatenate(G) if G else np.zeros((0, 2))
        G = G[(G[:, 1] >= 5) & (G[:, 1] <= 20) & (np.abs(G[:, 0]) < 6)]
        Pp = [dense(v) for v, s, l in zip(o.get("vectors", []), o.get("scores", []), o.get("labels", [])) if int(l) == 3 and float(s) >= 0.3]
        Pp = np.concatenate(Pp) if Pp else np.zeros((0, 2))
        Pw = Pp[(Pp[:, 1] >= 5) & (Pp[:, 1] <= 20) & (np.abs(Pp[:, 0]) < 6)] if len(Pp) else Pp
        if len(G):
            d = mind(G, Pp); rec.append(float(np.mean(d < 1.5)))
            ga = G[(np.abs(G[:, 0]) >= 2.5) & (np.abs(G[:, 0]) <= 5)]
            if len(ga):
                rec_adj.append(float(np.mean(mind(ga, Pp) < 1.5)))
        if len(Pw):
            prec.append(float(np.mean(mind(Pw, G) < 1.5)) if len(G) else 0.0)
        nfr += 1
    out = dict(evaldir=evaldir, frames=nfr, stride=stride,
               mode_lat_range_12m_med=float(np.median(lat12)) if lat12 else None,
               mode_lat_range_12m_p90=float(np.percentile(lat12, 90)) if lat12 else None,
               center_recall_1p5=float(np.mean(rec)) if rec else None, center_recall_adjlane_1p5=float(np.mean(rec_adj)) if rec_adj else None,
               center_precision_1p5=float(np.mean(prec)) if prec else None, frames_with_pred_center=len(prec))
    t = open(sorted(glob.glob(f"{evaldir}/eval_*.log"))[-1]).read()
    mm = re.findall(r"^\{'bbox_NuScenes.*\}$", t, re.M)
    if mm:
        d = ast.literal_eval(mm[-1])
        out.update({k.split("/")[-1]: d[k] for k in ("bbox_NuScenes/mAP", "bbox_NuScenes/NDS", "NuscMap_chamfer/mAP", "NuscMap_chamfer/Center_AP",
                                                     "car_EPA", "pedestrian_EPA", "car_min_ade_err", "car_min_fde_err") if k in d})
    for k in ("plan_L2_1s", "plan_L2_2s", "plan_L2_3s", "plan_obj_box_col_1s", "plan_obj_box_col_2s", "plan_obj_box_col_3s"):
        v = re.findall(k + r":\s*([\d.]+)", t)
        if v:
            out[k] = float(v[-1])
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    o = main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 5)
    json.dump(o, open(sys.argv[3], "w"), indent=1) if len(sys.argv) > 3 else None
