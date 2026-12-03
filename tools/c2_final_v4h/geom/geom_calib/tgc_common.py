# 신규 사본(2026-12-03 22시대): tools/teacher_geom_calib/tgc_common.py — ROOT·입출력 경로만 v4H 용으로 바꿈(# 수정 표시). 나머지 무수정.
# 신규(2026-12-01): 교사 기하 정밀도 보정 + 시간 차분 속도(docs/teacher_geom_calib_velocity_20261201.md). CPU 전용, 기존 소스 무수정.
"""공통: 경로·분할·짝(기존 M1 함수 재사용)·지표."""
import hashlib
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))  # 수정: 사본 위치(tools/c2_final_v4h/geom/geom_calib)
sys.path.insert(0, os.path.join(ROOT, "tools/teacher_geometry_sensors"))
import tg_common as T  # noqa: E402  (M1 greedy_class, sec_unit, condition, DET, NO_VEL 재사용)

OUT = os.path.join(ROOT, os.environ.get("V4H_TGC_OUT", "results/c2_final_v4h_20261203/geom_calib"))  # 수정: v4H 출력
SLOTS = os.path.join(OUT, "slots.pkl")
FRAMES = os.path.join(OUT, "frames.pkl")
GEOM_IN = os.path.join(ROOT, os.environ.get("V4H_GEOM_IN", "results/c2_final_v4h_20261203/geom/teacher_geom_reghead.npz"))  # 수정: reghead 기하
GEOM_OUT = os.path.join(ROOT, os.environ.get("V4H_GEOM_OUT", "results/c2_final_v4h_20261203/geom/teacher_geom_calib_v4h.npz"))  # 수정: v4H 보정 npz
DET = T.DET
NO_VEL = T.NO_VEL
CLS_GROUP = {"car": "veh", "truck": "veh", "construction_vehicle": "veh", "bus": "veh", "trailer": "veh",
             "pedestrian": "ped", "motorcycle": "cyc", "bicycle": "cyc", "barrier": "stat", "traffic_cone": "stat"}
RBINS = [0.0, 10.0, 20.0, 30.0]
MOVE_TH = 0.5


def scene_fold(scene_token):
    """train 장면 2 겹: sha1 마지막 16 진 자리 짝 = S0, 홀 = S1 (사전 등록 §1)."""
    return int(hashlib.sha1(scene_token.encode()).hexdigest()[-1], 16) % 2


def rbin(r):
    return np.searchsorted(RBINS, np.asarray(r), side="right") - 1


def match_frame(tp, tn, gp, gn, gate=2.0):
    return T.greedy_class(np.asarray(tp, float).reshape(-1, 2), list(tn), np.asarray(gp, float).reshape(-1, 2), list(gn), gate)


# ------------------------------------------------------------------ 지표
def average_precision(score, y):
    o = np.argsort(-score, kind="stable"); y = np.asarray(y, float)[o]
    tp = np.cumsum(y); prec = tp / np.arange(1, len(y) + 1)
    return float((prec * y).sum() / max(y.sum(), 1))


def auc(score, y):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, score))


def logloss(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def ece(p, y, nb=10):
    o = np.argsort(p, kind="stable"); bins = np.array_split(o, nb)
    return float(sum(len(b) * abs(p[b].mean() - y[b].mean()) for b in bins) / len(p))


def conf_metrics(p, y, tokens, slot):
    p = np.asarray(p, float); y = np.asarray(y, float)
    out = dict(n=int(len(y)), base_rate=float(y.mean()), AP=average_precision(p, y), AUC=auc(p, y), logloss=logloss(p, y),
               brier=float(np.mean((p - y) ** 2)), ECE=ece(p, y))
    top = np.argsort(-p, kind="stable")[: len(p) // 2]
    out["prec_top50pct"] = float(y[top].mean())
    # 표본별 상위 4 칸: 확신도 순 vs 교사 칸 순서
    import pandas as pd
    d = pd.DataFrame(dict(t=tokens, s=slot, p=p, y=y))
    d["rk_conf"] = d.groupby("t")["p"].rank(ascending=False, method="first")
    out["prec_top4_conf"] = float(d.y[d.rk_conf <= 4].mean())
    out["prec_top4_order"] = float(d.y[d.s < 4].mean())
    return out


def vel_metrics(vx, vy, gvx, gvy, names, text_moving=None):
    vx = np.asarray(vx, float); vy = np.asarray(vy, float); gvx = np.asarray(gvx, float); gvy = np.asarray(gvy, float)
    names = np.asarray(names)
    nv = ~np.isin(names, NO_VEL)
    err = np.hypot(vx - gvx, vy - gvy); gs = np.hypot(gvx, gvy); ps = np.hypot(vx, vy)
    ok = np.isfinite(err)
    mov = gs >= MOVE_TH
    out = dict(n=int(len(err)), n_na=int((~ok).sum()), n_ave=int((nv & ok).sum()),
               AVE=float(np.mean(err[nv & ok])), AVE_moving=float(np.mean(err[nv & ok & mov])),
               AVE_static=float(np.mean(err[nv & ok & ~mov])), speed_err=float(np.mean(np.abs(ps - gs)[ok])))
    vals = [float(np.mean(err[(names == c) & ok])) for c in DET if c not in NO_VEL and ((names == c) & ok).sum() >= 10]
    out["mAVE_cls"] = float(np.mean(vals))
    pm = (ps >= MOVE_TH) if text_moving is None else np.asarray(text_moving, bool)
    pm = pm[ok]; g = mov[ok]
    rec = (pm & g).sum() / max(g.sum(), 1); spec = (~pm & ~g).sum() / max((~g).sum(), 1)
    out["bacc_moving"] = float((rec + spec) / 2)
    return out


def scene_boot_delta(a, b, scenes, n=1000, seed=20261201):
    """쌍 차 (b − a) 평균의 장면 붓스트랩 95 % 구간. a, b: 물체별 값(같은 길이, nan 제외)."""
    a = np.asarray(a, float); b = np.asarray(b, float); scenes = np.asarray(scenes)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b, scenes = a[ok], b[ok], scenes[ok]
    us, inv = np.unique(scenes, return_inverse=True)
    sa = np.bincount(inv, a, len(us)); sb = np.bincount(inv, b, len(us)); c = np.bincount(inv, minlength=len(us))
    rng = np.random.default_rng(seed); idx = rng.integers(0, len(us), size=(n, len(us)))
    d = (sb[idx].sum(1) - sa[idx].sum(1)) / c[idx].sum(1)
    return dict(delta=float(b.mean() - a.mean()), lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)))


def text_vel(motion, vsec, speed):
    """M4 텍스트 속도(라이다 축). na → nan."""
    if motion == "moving":
        u = T.sec_unit(vsec); return speed * u[0], speed * u[1]
    if motion == "static":
        return 0.0, 0.0
    return math.nan, math.nan
