# 수정(2026-11-26): 사용자 지시 "기존 2B 교사로 3D 기하 개선 방안 모색" — 새 파일. 관문 B: 18층 캐시 문맥 영상 토큰이 학생 오차를 보완하는가(CPU).
"""docs/teacher2b_geometry_options_20261126.md §2 관문 B.
사용: CUDA_VISIBLE_DEVICES="" python tools/teacher2b_geom/residual_probe.py --out results/teacher2b_geom_20261126/gateB_probe.json"""
import argparse
import json  # noqa
import multiprocessing as mp
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/teacher_geom_pilot"))
import pcg_common as P  # noqa: E402
from eval_pcg import _CPU, greedy  # noqa: E402

CACHE = ROOT / "data/nuscenes/laq_cache/context"
CLASSES = P.CLASSES
GH, GW, TPC = 10, 18, 180


def patch_of(xyz, info):
    """라이다 점 → (캠 번호, 행, 열) 또는 None. 캠 순서 = 캐시 순서(pcg_common.CAMS)."""
    for ci, cn in enumerate(P.CAMS):
        cam = info["cams"][cn]
        pc = P.to_cam(xyz, cam)[0]
        if pc[2] < P.MIN_DEPTH:
            continue
        K = np.asarray(cam["cam_intrinsic"])
        u = K[0, 0] * pc[0] / pc[2] + K[0, 2]; v = K[1, 1] * pc[1] / pc[2] + K[1, 2]
        if 0 <= u < P.IMG_W and 0 <= v < P.IMG_H:
            return ci, min(int(v / P.IMG_H * GH), GH - 1), min(int(u / P.IMG_W * GW), GW - 1)
    return None


def feat(H, pt):
    ci, r, c = pt
    g = H[ci * TPC:(ci + 1) * TPC].reshape(GH, GW, -1)
    nb = g[max(r - 1, 0):r + 2, max(c - 1, 0):c + 2].reshape(-1, g.shape[-1]).mean(0)
    return np.concatenate([g[r, c], nb]).astype(np.float16)


def load_ctx(tok):
    return torch.load(CACHE / f"{tok}.pt", map_location="cpu", weights_only=False)["hidden"][:6 * TPC].float().numpy()


_G = {}


def work(i):
    infos, res, ctrl = _G["infos"], _G["res"], _G["ctrl"]
    info, r = infos[i], res[i]["img_bbox"]
    H = load_ctx(info["token"]); Hcs = [load_ctx(infos[k]["token"]) for k in ctrl[i]]
    gb = info["gt_boxes"]; gn = info["gt_names"]; gv = info["gt_velocity"]
    gi = np.where(info["valid_flag"] & np.isin(gn, CLASSES) & (np.linalg.norm(gb[:, :2], axis=1) <= 50))[0]
    pb = r["boxes_3d"].numpy().astype(np.float64); ps = r["scores_3d"].numpy(); pl = r["labels_3d"].numpy()
    hi = np.where(ps >= 0.3)[0]
    matched_gt = {}   # gt index -> student box index (same class, 2 m greedy)
    for c in np.unique(gn[gi]) if len(gi) else []:
        g = gi[gn[gi] == c]; p = hi[pl[hi] == CLASSES.index(c)]
        if len(p):
            d = np.linalg.norm(gb[g, None, :2] - pb[None, p, :2], axis=2)
            for a, b in greedy(d, 2.0):
                matched_gt[int(g[a])] = int(p[b])
    out = dict(b1=[], b2=[], b3=[])
    scene = info["scene_token"]
    # B1
    lo = np.where((ps >= 0.05) & (ps < 0.3) & (np.hypot(pb[:, 0], pb[:, 1]) <= 50))[0]   # 수정(검토 A3): 정답 범위와 같게 50 m
    out["n_patch_none"] = 0
    for j in lo:
        c = int(pl[j])
        if not (0 <= c < 10):
            continue
        same_hi = hi[pl[hi] == c]
        if len(same_hi) and (np.linalg.norm(pb[same_hi, :2] - pb[j, :2], axis=1) <= 2.0).any():
            continue
        pt = patch_of(pb[j, :3], info)
        if pt is None:
            out["n_patch_none"] += 1
            continue
        g = gi[gn[gi] == CLASSES[c]] if len(gi) else gi
        free = [k for k in g if int(k) not in matched_gt]
        y = int(len(free) > 0 and (np.linalg.norm(gb[free, :2] - pb[j, :2], axis=1) <= 2.0).any())
        freeall = [k for k in gi if int(k) not in matched_gt]
        y_any = int(len(freeall) > 0 and (np.linalg.norm(gb[freeall, :2] - pb[j, :2], axis=1) <= 2.0).any())
        x, yv = pb[j, 0], pb[j, 1]
        # 수정(검토 B SHOULD): 기준 특징에 크기·방위·가장 가까운 고점수 상자 거리·주변 저점수 상자 수 추가
        dnh = float(np.linalg.norm(pb[hi, :2] - pb[j, :2], axis=1).min()) if len(hi) else 60.0
        nlow = int((np.linalg.norm(pb[lo, :2] - pb[j, :2], axis=1) <= 4.0).sum())
        base = [np.log(ps[j] / (1 - ps[j])), np.hypot(x, yv), np.sin(np.arctan2(x, yv)), np.cos(np.arctan2(x, yv)), pb[j, 2],
                np.hypot(pb[j, 7], pb[j, 8]), np.log(pb[j, 3] + 1e-3), np.log(pb[j, 4] + 1e-3), np.log(pb[j, 5] + 1e-3),
                np.sin(pb[j, 6]), np.cos(pb[j, 6]), min(dnh, 60.0), nlow] + list(np.eye(10)[c])
        out["b1"].append((scene, y, np.array(base, np.float32), feat(H, pt), [feat(Hc_, pt) for Hc_ in Hcs], y_any))
    # B2 / B3
    for k, j in matched_gt.items():
        pt = patch_of(pb[j, :3], info)
        if pt is None:
            continue
        c = int(pl[j]); x, yv = pb[j, 0], pb[j, 1]
        common = [ps[j], x, yv, np.hypot(x, yv)] + list(np.eye(10)[c])
        ft, fc = feat(H, pt), [feat(Hc_, pt) for Hc_ in Hcs]
        rng_res = float(np.hypot(gb[k, 0], gb[k, 1]) - np.hypot(x, yv))
        out["b3"].append((scene, np.array([rng_res], np.float32), np.array(common + list(pb[j, 3:6]), np.float32), ft, fc))
        if np.all(np.isfinite(gv[k])) and np.hypot(*gv[k]) >= 0.5:
            vres = np.asarray(gv[k], np.float64) - pb[j, 7:9]
            out["b2"].append((scene, vres.astype(np.float32), np.array(common + [pb[j, 7], pb[j, 8], np.hypot(pb[j, 7], pb[j, 8])], np.float32), ft, fc))
    return out


def scene_folds(scenes, k=5, seed=0):
    us = sorted(set(scenes)); rng = np.random.default_rng(seed); rng.shuffle(us)
    f = {s: i % k for i, s in enumerate(us)}
    return np.array([f[s] for s in scenes])


def pca_fit(X, d=64):
    # 수정(2026-11-26): float32 SVD 가 NaN 을 냈다(스모크) — float64 공분산 고유분해로 계산(수치 원인 제거).
    X = X.astype(np.float64)
    mu = X.mean(0); Xc = X[::max(1, len(X) // 20000)] - mu
    w, V = np.linalg.eigh(Xc.T @ Xc / max(len(Xc) - 1, 1))
    W = V[:, ::-1][:, :d]
    if not np.isfinite(W).all():
        raise RuntimeError("PCA 비유한")
    return mu, W


def std_fit(X):
    m, s = X.mean(0), X.std(0) + 1e-6
    return lambda Z: (Z - m) / s


def oof_logit(base, T, y, folds):
    from sklearn.linear_model import LogisticRegression
    out = np.zeros(len(y))
    for f in range(folds.max() + 1):
        tr, te = folds != f, folds == f
        if T is not None:
            mu, W = pca_fit(T[tr].astype(np.float32)); Z = (T.astype(np.float64) - mu) @ W
            X = np.concatenate([base, Z], 1)
        else:
            X = base
        sf = std_fit(X[tr])
        m = LogisticRegression(C=1.0, max_iter=2000).fit(sf(X[tr]), y[tr])
        out[te] = m.decision_function(sf(X[te]))
    return out


def oof_ridge(base, T, Y, folds, scenes):
    from sklearn.linear_model import Ridge
    out = np.zeros_like(Y)
    for f in range(folds.max() + 1):
        tr, te = folds != f, folds == f
        if T is not None:
            mu, W = pca_fit(T[tr].astype(np.float32)); Z = (T.astype(np.float64) - mu) @ W
            X = np.concatenate([base, Z], 1)
        else:
            X = base
        sf = std_fit(X[tr]); Xtr, Ytr = sf(X[tr]), Y[tr]
        inner = scene_folds([s for s, t in zip(scenes, tr) if t], 3, seed=f + 1)
        best, ba = None, None
        for al in (1, 10, 100, 1000):
            sse = 0.0
            for g in range(3):
                a_, b_ = inner != g, inner == g
                p = Ridge(alpha=al).fit(Xtr[a_], Ytr[a_]).predict(Xtr[b_])
                sse += ((p - Ytr[b_]) ** 2).sum()
            if best is None or sse < best:
                best, ba = sse, al
        out[te] = Ridge(alpha=ba).fit(Xtr, Ytr).predict(sf(X[te]))
    return out


def auroc(y, s, folds=None):
    """수정(검토 A2): 겹마다 눈금이 다른 OOF 점수를 한데 모으지 않고 겹별 AUROC 의 평균."""
    from sklearn.metrics import roc_auc_score
    if folds is None:
        return float(roc_auc_score(y, s))
    v = [roc_auc_score(y[folds == f], s[folds == f]) for f in np.unique(folds) if 0 < y[folds == f].mean() < 1]
    return float(np.mean(v))


def r2(Y, Pr):
    return float(1 - ((Y - Pr) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum())


def boot(scenes, fn, n=1000, seed=0):
    us = sorted(set(scenes)); idx = {s: [] for s in us}
    for i, s in enumerate(scenes):
        idx[s].append(i)
    rng = np.random.default_rng(seed); vals = []
    for _ in range(n):
        pick = rng.integers(0, len(us), len(us))
        ii = np.concatenate([idx[us[p]] for p in pick])
        vals.append(fn(ii))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--infos", default="results/nusc_trainsub/stride4/nuscenes_infos_train_s4.pkl")
    ap.add_argument("--pred", default="results/nusc_trainsub/calib_s2_base/results.pkl")
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    infos = pickle.load(open(ROOT / a.infos, "rb"))["infos"]
    res = _CPU(open(ROOT / a.pred, "rb")).load()
    assert len(infos) == len(res)
    n = len(infos)
    sel = np.sort(np.random.default_rng(0).choice(n, a.n, replace=False))
    # 수정(검토): fold 밖 교사 단언 + 대조 3 개(다른 장면·같은 교사)
    tinfo = {}
    for f in ("teacher_A.jsonl", "teacher_B.jsonl"):
        for line in open(ROOT / "data/nuscenes/laq_cache/_index" / f):
            q = json.loads(line); tinfo[q["token"]] = (q["teacher"], q["part"])
    for i in sel:
        t, part = tinfo[infos[i]["token"]]
        if not part.startswith("train.") or part.endswith("." + t):
            raise RuntimeError(f"fold 안 교사 {infos[i]['token']} {t} {part}")
    ctrl = {}
    for i in sel:
        out_, k = [], 1
        while len(out_) < 3:
            j = (i + k * n // 4) % n
            while infos[j]["scene_token"] == infos[i]["scene_token"] or tinfo[infos[j]["token"]][0] != tinfo[infos[i]["token"]][0]:
                j = (j + 1) % n
            out_.append(j); k += 1
        ctrl[int(i)] = out_
    _G.update(infos=infos, res=res, ctrl=ctrl)
    with mp.get_context("fork").Pool(a.workers) as pool:
        parts = pool.map(work, [int(i) for i in sel], chunksize=8)
    print(f"[특징] {time.time() - t0:.0f}s", flush=True)
    R = dict(n_samples=int(a.n), student=a.pred, note="교사 토큰 = 18층 문맥 영상 토큰(학생 상자 중심 투영 칸 + 3×3 평균), 대조 = 다른 장면 표본 같은 칸")
    # B1
    b1 = [x for p in parts for x in p["b1"]]
    R["n_patch_none_b1"] = int(sum(p["n_patch_none"] for p in parts))
    sc = [x[0] for x in b1]; y = np.array([x[1] for x in b1]); yany = np.array([x[5] for x in b1]); base = np.stack([x[2] for x in b1])
    T = np.stack([x[3] for x in b1]); folds = scene_folds(sc)
    for lab_name, yy in (("B1", y), ("B1_class_agnostic", yany)):
        s0 = oof_logit(base, None, yy, folds); s1 = oof_logit(base, T, yy, folds)
        a0, a1 = auroc(yy, s0, folds), auroc(yy, s1, folds)
        actl = [auroc(yy, oof_logit(base, np.stack([x[4][k] for x in b1]), yy, folds), folds) for k in range(3)]
        ci = boot(sc, lambda ii: auroc(yy[ii], s1[ii], folds[ii]) - auroc(yy[ii], s0[ii], folds[ii]))
        R[lab_name] = dict(n=len(yy), n_pos=int(yy.sum()), pos_rate=float(yy.mean()), auroc_base=a0, auroc_base_teacher=a1,
                           auroc_base_controls=actl, delta=a1 - a0, delta_ci95=ci, teacher_minus_control=a1 - max(actl),
                           auroc_score_only=auroc(yy, base[:, 0], folds),
                           inconclusive=bool(yy.sum() < 200),
                           pass_=bool(yy.sum() >= 200 and a1 - a0 >= 0.02 and ci[0] > 0 and a1 - max(actl) >= 0.01))
        print(lab_name, R[lab_name], flush=True)
    for key in ("b2", "b3"):
        L = [x for p in parts for x in p[key]]
        sc = [x[0] for x in L]; Y = np.stack([x[1] for x in L]).astype(np.float64); base = np.stack([x[2] for x in L])
        T = np.stack([x[3] for x in L]); folds = scene_folds(sc)
        p0 = oof_ridge(base, None, Y, folds, sc); p1 = oof_ridge(base, T, Y, folds, sc)
        r0, r1 = r2(Y, p0), r2(Y, p1)
        r2_ = max(r2(Y, oof_ridge(base, np.stack([x[4][k] for x in L]), Y, folds, sc)) for k in range(3))
        r0f = float(np.mean([r2(Y[folds == f], p0[folds == f]) for f in range(5)])); r1f = float(np.mean([r2(Y[folds == f], p1[folds == f]) for f in range(5)]))
        ci = boot(sc, lambda ii: r2(Y[ii], p1[ii]) - r2(Y[ii], p0[ii]))
        R[key.upper()] = dict(n=len(Y), target_rms=float(np.sqrt((Y ** 2).sum(1).mean())), r2_base=r0, r2_base_teacher=r1,
                              r2_base_control=r2_, delta=r1 - r0, delta_ci95=ci, teacher_minus_control=r1 - r2_,
                              rms_after_base_teacher=float(np.sqrt(((Y - p1) ** 2).sum(1).mean())),
                              r2_fold_mean_base=r0f, r2_fold_mean_base_teacher=r1f, inconclusive=bool(len(Y) < 500),
                              pass_=bool(len(Y) >= 500 and r1 - r0 >= 0.02 and ci[0] > 0 and r1 - r2_ >= 0.01))
        print(key.upper(), R[key.upper()], flush=True)
    R["seconds"] = round(time.time() - t0, 1)
    json.dump(R, open(ROOT / a.out, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
