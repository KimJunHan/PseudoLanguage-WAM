# 수정(2026-11-17): 교사 캐시 토큰 3D 탐침 — build.py 출력(train 표본 적합, val 평가)으로 선형/RBF 커널 ridge 탐침.
#   λ 와 이진 임계값은 train 안 장면 단위 5-fold OOF 예측으로만 고른다(val 미사용). 출력 probe_results.json
import json, pickle, sys, time
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = "/home1/irteam/data-vol1/src/HiP-AD_refactor"
OUT = f"{ROOT}/results/diag_teacher3d_probe_20261117"
sys.path.insert(0, f"{ROOT}/tools/diag/teacher3d_probe_20261117")
LAMS = 10.0 ** np.arange(-3, 5)


def load(split):
    d = np.load(f"{OUT}/{split}.npz")
    return {k: d[k] for k in d.files}


def pca_fit(X, k=64):
    X = X.astype(np.float32); mu = X.mean(0)
    w, U = np.linalg.eigh(np.cov((X - mu).T))
    return mu, U[:, ::-1][:, :k].astype(np.float32)


def block_pca(tr, va, key, k=64):
    """(n, ..., 1536) → 마지막 축을 train 토큰으로 적합한 PCA k 차원으로 줄여 평탄화."""
    A, B = tr[key].astype(np.float32), va[key].astype(np.float32)
    mu, W = pca_fit(A.reshape(-1, A.shape[-1])[:: max(1, A.reshape(-1, A.shape[-1]).shape[0] // 60000)], k)
    f = lambda Z: ((Z - mu) @ W).reshape(len(Z), -1)
    return f(A), f(B)


def std_block(a, b, per_col=True):
    # 수정(2026-11-17): 희소 래스터 열(교사 문장 점유)은 열별 표준화가 드문 칸을 과대 확대 → 전역 척도만(per_col=False)
    mu = a.mean(0)
    sd = a.std(0) + 1e-6 if per_col else a.std() + 1e-6
    s = np.sqrt(a.shape[1])
    return (a - mu) / sd / s, (b - mu) / sd / s


def build_features(tr, va):
    F = {}
    F["ego"] = (tr["ego"], va["ego"])
    F["ctx_txt"] = (np.concatenate([tr["ctx_txt"], tr["ctx_last"]], 1).astype(np.float32),
                    np.concatenate([va["ctx_txt"], va["ctx_last"]], 1).astype(np.float32))
    F["ctx_img"] = (tr["ctx_img_pca"].reshape(len(tr["ego"]), -1).astype(np.float32),
                    va["ctx_img_pca"].reshape(len(va["ego"]), -1).astype(np.float32))
    for k in ("det_f", "trk", "mot", "plan"):
        F[k] = block_pca(tr, va, k)
    F["map_act"] = (np.concatenate([tr["map"], tr["act"]], 1).astype(np.float32), np.concatenate([va["map"], va["act"]], 1).astype(np.float32))
    F["txt_parsed"] = (np.concatenate([tr["txt_obj"].reshape(len(tr["ego"]), -1), tr["txt_occ"], tr["txt_vel"].reshape(len(tr["ego"]), -1)], 1),
                       np.concatenate([va["txt_obj"].reshape(len(va["ego"]), -1), va["txt_occ"], va["txt_vel"].reshape(len(va["ego"]), -1)], 1))
    S = {k: std_block(*v, per_col=(k != "txt_parsed")) for k, v in F.items()}
    cat = lambda names: tuple(np.concatenate([S[n][i] for n in names], 1) for i in (0, 1))
    sets = {
        "ego_only": cat(["ego"]),
        "ctx_text_tokens": cat(["ctx_txt"]),
        "ctx_image_tokens": cat(["ctx_img"]),
        "detection_tokens": cat(["det_f"]),
        "tracking_tokens": cat(["trk"]),
        "motion_tokens": cat(["mot"]),
        "answer_tokens_all": cat(["det_f", "trk", "mot", "plan", "map_act"]),
        "all_cache_tokens": cat(["ctx_img", "ctx_txt", "det_f", "trk", "mot", "plan", "map_act"]),
        "teacher_text_parsed": cat(["txt_parsed"]),
        "ego+teacher_text_parsed": cat(["ego", "txt_parsed"]),
        "all_cache_tokens+ego": cat(["ctx_img", "ctx_txt", "det_f", "trk", "mot", "plan", "map_act", "ego"]),
    }
    return sets


def folds(scenes, k=5, seed=0):
    u = np.unique(scenes); rng = np.random.default_rng(seed); rng.shuffle(u)
    g = {s: i % k for i, s in enumerate(u)}
    return np.array([g[s] for s in scenes])


class KR:
    """커널 ridge (eig 한 번 → 모든 λ). 목표 Y 는 중심화해서 넣는다."""
    def __init__(self, Ktr):
        self.w, self.U = np.linalg.eigh(Ktr)

    def coef(self, Y, lam):
        return self.U @ ((self.U.T @ Y) / (self.w + lam)[:, None])


def kernel(A, B, kind, gamma=None):
    if kind == "linear":
        return A @ B.T
    sa, sb = (A * A).sum(1), (B * B).sum(1)
    D = np.maximum(sa[:, None] + sb[None] - 2 * A @ B.T, 0)
    return np.exp(-gamma * D)


def fit_predict(Xtr, Xva, fold, Ys, kind="linear"):
    """Ys = {name: (Ytr, mask_tr)} (mask_tr: 학습 행 선택 또는 None). 반환 {name: (oof, pred_val, lam)}."""
    gamma = None
    if kind == "rbf":
        idx = np.random.default_rng(0).choice(len(Xtr), 500, replace=False)
        S = Xtr[idx]; q = (S * S).sum(1); d = np.maximum(q[:, None] + q[None] - 2 * S @ S.T, 0)
        gamma = 1.0 / np.median(d[d > 0])
    K = kernel(Xtr, Xtr, kind, gamma); Kva = kernel(Xva, Xtr, kind, gamma)
    out = {}
    groups = {}
    for name, (Y, m) in Ys.items():
        groups.setdefault(None if m is None else m.tobytes(), []).append(name)
    for mk, names in groups.items():
        m = Ys[names[0]][1]
        rows = np.arange(len(Xtr)) if m is None else np.where(m)[0]
        Kr = K[np.ix_(rows, rows)]; fr = fold[rows]
        oof = {n: np.zeros((len(rows), Ys[n][0].shape[1]), np.float64) for n in names}
        oofl = {n: {l: np.zeros_like(oof[n]) for l in LAMS} for n in names}
        for f in range(5):
            a, b = np.where(fr != f)[0], np.where(fr == f)[0]
            kr = KR(Kr[np.ix_(a, a)])
            KbU = Kr[np.ix_(b, a)] @ kr.U
            for n in names:
                Y = Ys[n][0][rows]; mu = Y[a].mean(0)
                UtY = kr.U.T @ (Y[a] - mu)
                for l in LAMS:
                    oofl[n][l][b] = KbU @ (UtY / (kr.w + l)[:, None]) + mu
        krf = KR(Kr)
        for n in names:
            Y = Ys[n][0][rows]
            errs = {l: ((oofl[n][l] - Y) ** 2).mean() for l in LAMS}
            lam = min(errs, key=errs.get)
            mu = Y.mean(0)
            pv = Kva[:, rows] @ krf.coef(Y - mu, lam) + mu
            out[n] = (oofl[n][lam], pv, float(lam), rows)
    return out


def bin_metrics(oof, ytr, pv, yva):
    auroc = roc_auc_score(yva.ravel(), pv.ravel()); ap = average_precision_score(yva.ravel(), pv.ravel())
    ths = np.quantile(oof, np.linspace(0.5, 0.995, 60))
    ious = [((oof >= t) & (ytr > 0.5)).sum() / max(((oof >= t) | (ytr > 0.5)).sum(), 1) for t in ths]
    t = ths[int(np.argmax(ious))]
    iou = ((pv >= t) & (yva > 0.5)).sum() / max(((pv >= t) | (yva > 0.5)).sum(), 1)
    return dict(auroc=round(float(auroc), 4), ap=round(float(ap), 4), iou=round(float(iou), 4))


def r2_skill(pv, yva, ytr_mean, mask=None):
    if mask is None:
        mask = np.ones_like(yva, bool)
    sse = ((pv - yva) ** 2)[mask].sum(); sst = ((np.broadcast_to(ytr_mean, yva.shape) - yva) ** 2)[mask].sum()
    return float(1 - sse / sst)


def student_raster(va):
    """참고: 최종 학생 2단계 검출(점수 연속값) → 같은 32×32 격자의 점유(셀별 최대 점수)·속도장."""
    from pyquaternion import Quaternion
    import build as BD
    infos = {i["token"]: i for i in pickle.load(open(f"{ROOT}/data/infos/nuscenes_fusion_infos_val.pkl", "rb"))["infos"]}
    res = json.load(open(f"{ROOT}/evaluation/hipad_nusc_laq_v2_teacher_stage2_e3_nuim_ema/results_nusc.json"))["results"]
    occ, vel = [], []
    for tok in va["token"]:
        info = infos[str(tok)]
        e2g_R = Quaternion(info["ego2global_rotation"]).rotation_matrix; e2g_t = np.array(info["ego2global_translation"])
        l2e_R = Quaternion(info["lidar2ego_rotation"]).rotation_matrix; l2e_t = np.array(info["lidar2ego_translation"])
        M = l2e_R.T @ e2g_R.T
        bx, vs, sc = [], [], []
        for d in res[str(tok)]:
            if d["detection_score"] < 0.05:
                continue
            p = M @ (np.array(d["translation"]) - e2g_t) - l2e_R.T @ l2e_t
            ax = M @ Quaternion(d["rotation"]).rotation_matrix[:, 0]
            w, l, h = d["size"]
            bx.append([p[0], p[1], p[2], l, w, h, np.arctan2(ax[1], ax[0])])
            vs.append((M @ np.array([*d["velocity"], 0.0]))[:2]); sc.append(d["detection_score"])
        o, v = BD.raster_boxes(np.array(bx).reshape(-1, 7), np.array(vs).reshape(-1, 2), np.array(sc))
        occ.append(o); vel.append(np.nan_to_num(v))
    return np.array(occ), np.array(vel)


def main():
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--only", default=""); ap.add_argument("--suffix", default="")
    args = ap.parse_args()
    t0 = time.time()
    tr, va = load("train"), load("val")
    n_tr, n_va = len(tr["ego"]), len(va["ego"])
    fold = folds(tr["scene"])
    sets = build_features(tr, va)
    print("features", {k: v[0].shape[1] for k, v in sets.items()}, f"{time.time() - t0:.0f}s", flush=True)
    # 목표
    def zf(a):
        return np.nan_to_num(a.astype(np.float64))
    vb_tr, vb_va = tr["y_vel_box"], va["y_vel_box"]
    mov_tr = (np.linalg.norm(zf(vb_tr), axis=-1) >= 0.5).astype(np.float64); mov_va = (np.linalg.norm(zf(vb_va), axis=-1) >= 0.5).astype(np.float64)
    rmov_tr = (zf(tr["y_radar_sp"]) >= 1.0).astype(np.float64); rmov_va = (zf(va["y_radar_sp"]) >= 1.0).astype(np.float64)
    T = {  # name: (Ytr, Yva, kind)
        "occ_gtbox": (tr["y_occ_box"], va["y_occ_box"], "bin"),
        "occ_lidar": (tr["y_occ_lidar"], va["y_occ_lidar"], "bin"),
        "occ_radar": (tr["y_occ_radar"], va["y_occ_radar"], "bin"),
        "moving_gtbox": (mov_tr, mov_va, "bin"),
        "moving_radar": (rmov_tr, rmov_va, "bin"),
        "lidar_logrange_72az": (tr["y_az_logr"], va["y_az_logr"], "reg"),
        "vel_gtbox_field": (zf(vb_tr).reshape(n_tr, -1), zf(vb_va).reshape(n_va, -1), "velfield"),
        "radar_radialvel_field": (zf(tr["y_radar_vr"]), zf(va["y_radar_vr"]), "radarfield"),
    }
    knn_tr, knn_va = tr["y_knn"].astype(np.float64), va["y_knn"].astype(np.float64)
    Ys = {k: (v[0].astype(np.float64), None) for k, v in T.items()}
    for s in range(5):
        m = np.isfinite(knn_tr[:, s, 0])
        Ys[f"knn{s}"] = (np.nan_to_num(knn_tr[:, s]), m)
    results = {}
    runs = [(n, "linear") for n in sets] + [(n, "rbf") for n in ("ego_only", "detection_tokens", "all_cache_tokens", "teacher_text_parsed")]
    if args.only:
        runs = [r for r in runs if r[0] in args.only.split(",")]
    for name, kind in runs:
        Xtr, Xva = sets[name]
        t1 = time.time()
        out = fit_predict(Xtr.astype(np.float64), Xva.astype(np.float64), fold, Ys, kind)
        R = {}
        for tn, (ytr, yva, typ) in T.items():
            oof, pv, lam, _ = out[tn]
            ytr = ytr.astype(np.float64); yva = yva.astype(np.float64); mu = ytr.mean(0)
            r = dict(lam=lam, r2_vs_meanmap=round(r2_skill(pv, yva, mu), 4))
            if typ == "bin":
                r.update(bin_metrics(oof, ytr, pv, yva))
            elif typ == "reg":
                r["mae_log"] = round(float(np.abs(pv - yva).mean()), 4)
            elif typ == "velfield":
                occ = va["y_occ_box"] > 0.5
                P, Y = pv.reshape(n_va, -1, 2), yva.reshape(n_va, -1, 2)
                r["vel_err_on_gt_occupied"] = round(float(np.linalg.norm(P - Y, axis=-1)[occ].mean()), 4)
                mv = occ & (np.linalg.norm(Y, axis=-1) >= 0.5)
                r["vel_err_on_gt_moving"] = round(float(np.linalg.norm(P - Y, axis=-1)[mv].mean()), 4)
                r["r2_on_gt_occupied"] = round(r2_skill(P, Y, mu.reshape(-1, 2), np.repeat(occ[..., None], 2, -1)), 4)
            elif typ == "radarfield":
                has = va["y_occ_radar"] > 0.5
                r["mae_on_radar_cells"] = round(float(np.abs(pv - yva)[has].mean()), 4)
                r["r2_on_radar_cells"] = round(r2_skill(pv, yva, mu, has), 4)
            R[tn] = r
        # K 최근접 객체
        for s in range(5):
            oof, pv, lam, _ = out[f"knn{s}"]
            m = np.isfinite(knn_va[:, s, 0]); Y = np.nan_to_num(knn_va[:, s])[m]; P = pv[m]
            mu = Ys[f"knn{s}"][0][Ys[f"knn{s}"][1]].mean(0)
            R[f"knn{s}"] = dict(lam=lam, r2_xy=round(r2_skill(P[:, :2], Y[:, :2], mu[:2]), 4), r2_vxvy=round(r2_skill(P[:, 2:], Y[:, 2:], mu[2:]), 4),
                                center_err_m=round(float(np.linalg.norm(P[:, :2] - Y[:, :2], axis=1).mean()), 3),
                                center_err_meanbaseline_m=round(float(np.linalg.norm(mu[:2] - Y[:, :2], axis=1).mean()), 3),
                                vel_err=round(float(np.linalg.norm(P[:, 2:] - Y[:, 2:], axis=1).mean()), 3),
                                vel_err_zero=round(float(np.linalg.norm(Y[:, 2:], axis=1).mean()), 3), n_val=int(m.sum()))
        results[f"{name}|{kind}"] = R
        print(name, kind, f"{time.time() - t1:.0f}s", json.dumps({k: R[k] for k in ("occ_gtbox", "occ_lidar", "occ_radar", "lidar_logrange_72az", "knn0")}), flush=True)
        json.dump(results, open(f"{OUT}/probe_results{args.suffix}.json", "w"), indent=1)
    # 직접 예측(적합 없음): 교사 문장 래스터, 학생 검출 래스터, 평균 지도
    direct = {}
    so, sv = student_raster(va)
    occ = va["y_occ_box"] > 0.5
    Yv = zf(vb_va)
    for nm, (po, pvv) in dict(teacher_text_raster=(va["txt_occ"], va["txt_vel"]), student_detections_raster=(so, sv),
                             mean_map=(np.broadcast_to(tr["y_occ_box"].mean(0), occ.shape), np.broadcast_to(zf(vb_tr).mean(0), Yv.shape))).items():
        d = {}
        for tn in ("occ_gtbox", "occ_lidar", "occ_radar", "moving_gtbox"):
            y = T[tn][1]
            score = po if tn != "moving_gtbox" else po * (np.linalg.norm(pvv, axis=-1) >= 0.5)
            d[tn] = dict(auroc=round(float(roc_auc_score(y.ravel(), np.asarray(score).ravel())), 4),
                         ap=round(float(average_precision_score(y.ravel(), np.asarray(score).ravel())), 4))
            if nm != "mean_map":
                th = 0.5 if nm == "teacher_text_raster" else 0.3
                d[tn]["iou_at_th"] = round(float(((score >= th) & (y > 0.5)).sum() / max(((score >= th) | (y > 0.5)).sum(), 1)), 4)
        d["vel_err_on_gt_occupied"] = round(float(np.linalg.norm(pvv - Yv, axis=-1)[occ].mean()), 4)
        mv = occ & (np.linalg.norm(Yv, axis=-1) >= 0.5)
        d["vel_err_on_gt_moving"] = round(float(np.linalg.norm(pvv - Yv, axis=-1)[mv].mean()), 4)
        direct[nm] = d
    d0 = dict(vel_err_on_gt_occupied=round(float(np.linalg.norm(Yv, axis=-1)[occ].mean()), 4),
              vel_err_on_gt_moving=round(float(np.linalg.norm(Yv, axis=-1)[occ & (np.linalg.norm(Yv, axis=-1) >= 0.5)].mean()), 4))
    direct["zero_velocity"] = d0
    results["_direct"] = direct
    results["_meta"] = dict(n_train=n_tr, n_val=n_va, grid="32x32 cells of 3.2 m over +-51.2 m (lidar frame)", lams=LAMS.tolist())
    json.dump(results, open(f"{OUT}/probe_results{args.suffix}.json", "w"), indent=1)
    print(json.dumps(direct, indent=1))
    print("total", f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
