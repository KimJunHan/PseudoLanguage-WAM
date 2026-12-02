# 수정(2026-12-01): 사용자 지시 "교사 거리 정밀도·재현율·먼 물체·속도 개선" — 새 파일(CPU 공용 모듈).
"""교사 기하 정확도 개선(docs/teacher_geom_accuracy_20261201.md) 공용 모듈.
- 집합: 평가 E(train.B 안, sha1 규칙, ≈2,000), 선택 S(train.B 의 E 와 다른 장면, ≈500), 파일럿 학습(train.A − holdout.A).
- 이전 키프레임 체인(같은 장면, 시간순 직전 k 번째).
- 평가: tools/teacher_geometry_sensors 의 M1(클래스별 2 m/4 m 탐욕 짝)·M2(거리 r)·M4(속도 벡터 오차)·M6(이동 0.5 m/s)·M8(장면 붓스트랩)
  규칙을 그대로 train 표본에 적용한다. val 은 읽지 않는다(경로 검사).
"""
import hashlib
import json
import os
import pickle
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools/teacher_geometry_sensors"))
sys.path.insert(0, os.path.join(ROOT, "tools/vla_teacher"))
import tg_common as T  # noqa: E402  (M1 탐욕 짝·붓스트랩·좌표 변환 재사용)

OUT = os.path.join(ROOT, "results/teacher_geom_accuracy_20261201")
INFO_TRAIN = os.path.join(ROOT, "data/infos/nuscenes_infos_train.pkl")
FOLD = os.path.join(ROOT, "data/vla_teacher/v2/fold_split.json")
GT_TRAIN = os.path.join(ROOT, "data/vla_teacher/v2/teacher_gt_train.jsonl")
SALT = "tga20261201"
N_E, N_S = 2000, 500
E_SCENE_FRAC = 0.7          # train.B 장면을 sha1(장면) 순으로 앞 70 % = E 장면 풀, 나머지 = S 장면 풀
DET = T.DET
NO_VEL = T.NO_VEL
GATE, GATE2, CAND_R, MOVE_TH = T.GATE, T.GATE2, T.CAND_R, T.MOVE_TH
DIST_BINS = T.DIST_BINS


def sha1(s):
    return hashlib.sha1((SALT + s).encode()).hexdigest()


def load_infos():
    if "val" in os.path.basename(INFO_TRAIN):
        raise RuntimeError("val infos 사용 금지")
    return pickle.load(open(INFO_TRAIN, "rb"))["infos"]


def prev_chain(infos):
    """token → [info(t), info(t-1), info(t-2), info(t-3)] (없으면 None). 같은 장면 시간순."""
    by = {}
    for i in infos:
        by.setdefault(i["scene_token"], []).append(i)
    out = {}
    for lst in by.values():
        lst.sort(key=lambda x: x["timestamp"])
        for k, i in enumerate(lst):
            out[i["token"]] = [lst[k - j] if k - j >= 0 else None for j in range(4)]
    return out


def load_sets():
    d = json.load(open(os.path.join(OUT, "sets.json")))
    return d


def scene_conditions():
    sc = json.load(open(os.path.join(ROOT, "data/nuscenes/v1.0-trainval/scene.json")))
    return {s["token"]: T.condition(s["description"]) for s in sc}


def label8(tokens):
    tokens = set(tokens); out = {}
    with open(GT_TRAIN) as f:
        for line in f:
            k = line.find('"token": "')
            t = line[k + 10:k + 42]
            if t not in tokens:
                continue
            r = json.loads(line)
            out[r["token"]] = [int(o["box_index"]) for o in r["targets"]["objects"]]
    return out


def candidates(info):
    """M1 후보 GT: 10 클래스, LiDAR 점 ≥ 1, BEV ≤ 57 m. 반환 색인 배열."""
    gb = np.asarray(info["gt_boxes"]); gn = np.asarray(info["gt_names"]); npts = np.asarray(info["num_lidar_pts"])
    if len(gb) == 0:
        return np.zeros(0, int)
    ok = np.isin(gn, DET) & (npts >= 1) & (np.hypot(gb[:, 0], gb[:, 1]) <= CAND_R)
    return np.nonzero(ok)[0]


# ------------------------------------------------------------------ 평가(교사 무관 형식)
# 교사 물체 = dict(cls, x, y, v=(vx,vy) 또는 None, moving=bool 또는 None)  (라이다 프레임, x 오른쪽, y 앞)
def match_sample(info, objs, gate):
    cand = candidates(info)
    gb = np.asarray(info["gt_boxes"])
    gp = gb[cand, :2] if len(cand) else np.zeros((0, 2))
    gn = np.asarray(info["gt_names"])[cand] if len(cand) else np.zeros(0, "U1")
    tp = np.array([[o["x"], o["y"]] for o in objs]) if objs else np.zeros((0, 2))
    tn = [o["cls"] for o in objs]
    pairs = T.greedy_class(tp, tn, gp, gn, gate)
    return cand, {i: int(cand[j]) for i, j in pairs.items()}


def evaluate(teacher, tokens, infos_by_tok, lab8, conds, gates=(GATE, GATE2)):
    """teacher: token → list(obj). 반환 (rows_t, rows_g): 표본·물체 단위 기록(붓스트랩용)."""
    rt, rg = [], []
    for t in tokens:
        info = infos_by_tok[t]; objs = teacher.get(t)
        if objs is None:
            raise KeyError(f"교사 답 없음 {t}")
        sc = info["scene_token"]; cond = conds[sc]
        gb = np.asarray(info["gt_boxes"]); gvel = np.asarray(info["gt_velocity"]); gn = np.asarray(info["gt_names"])
        res = {g: match_sample(info, objs, g) for g in gates}
        cand, p2 = res[GATE]; _, p4 = res[GATE2]
        inv2 = {j: i for i, j in p2.items()}; inv4 = {j: i for i, j in p4.items()}
        for i, o in enumerate(objs):
            rt.append(dict(token=t, scene=sc, cond=cond, cls=o["cls"], r=float(np.hypot(o["x"], o["y"])),
                           m2=i in p2, m4=i in p4))
        l8 = set(lab8.get(t, []))
        for j in cand:
            rG = float(np.hypot(gb[j, 0], gb[j, 1])); vG = gvel[j] if j < len(gvel) else np.array([np.nan, np.nan])
            row = dict(token=t, scene=sc, cond=cond, cls=str(gn[j]), rG=rG, in8=j in l8, vgx=float(vG[0]), vgy=float(vG[1]),
                       ok2=j in inv2, ok4=j in inv4, gidx=int(j))
            # 짝 없는 보충(문 없음): 같은 클래스 교사 칸 중 최근접의 |r_T − r_GT|
            same = [o for o in objs if o["cls"] == gn[j]]
            if same:
                d = [np.hypot(o["x"] - gb[j, 0], o["y"] - gb[j, 1]) for o in same]
                on = same[int(np.argmin(d))]; row["nn_dr"] = abs(float(np.hypot(on["x"], on["y"])) - rG)
            else:
                row["nn_dr"] = np.nan
            if j in inv2:
                o = objs[inv2[j]]
                row["dr"] = float(np.hypot(o["x"], o["y"])) - rG
                v = o.get("v")
                row["tvx"], row["tvy"] = (np.nan, np.nan) if v is None else (float(v[0]), float(v[1]))
                row["tmov"] = o.get("moving")
            rg.append(row)
    return rt, rg


def ratio_ci(num, den, scenes, n=1000, seed=20261201):
    num = np.asarray(num, float); den = np.asarray(den, float); scenes = np.asarray(scenes)
    if den.sum() == 0:
        return [float("nan")] * 3 + [0]
    us, inv = np.unique(scenes, return_inverse=True)
    sn = np.bincount(inv, weights=num, minlength=len(us)); sd = np.bincount(inv, weights=den, minlength=len(us))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(us), size=(n, len(us)))
    bs = sn[idx].sum(1) / np.maximum(sd[idx].sum(1), 1e-9)
    return [float(num.sum() / den.sum()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), int(den.sum())]


def summarize(rt, rg):
    """사전 등록 지표 묶음(docs §4)."""
    import pandas as pd
    t = pd.DataFrame(rt); g = pd.DataFrame(rg)
    out = {}
    for ck in ("all", "day", "rain", "night"):
        ts = t if ck == "all" else t[t.cond == ck]; gs = g if ck == "all" else g[g.cond == ck]
        if len(gs) == 0:
            continue
        g8 = gs[gs.in8]
        o = dict(n_teacher=int(len(ts)), n_gt=int(len(gs)),
                 prec2=ratio_ci(ts.m2.astype(float), np.ones(len(ts)), ts.scene) if len(ts) else None,
                 prec4=ratio_ci(ts.m4.astype(float), np.ones(len(ts)), ts.scene) if len(ts) else None,
                 rec8_2=ratio_ci(g8.ok2.astype(float), np.ones(len(g8)), g8.scene),
                 rec8_4=ratio_ci(g8.ok4.astype(float), np.ones(len(g8)), g8.scene),
                 recall_all_2=ratio_ci(gs.ok2.astype(float), np.ones(len(gs)), gs.scene))
        m = gs[gs.ok2]
        if len(m):
            o["dr_abs_2m"] = list(T.bootstrap_ci(np.abs(m.dr.values), m.scene.values))
            o["dr_signed_2m"] = list(T.bootstrap_ci(m.dr.values, m.scene.values))
            bins = {}
            for lo, hi in DIST_BINS:
                mb = m[(m.rG >= lo) & (m.rG < hi)]
                ub = g8[(g8.rG >= lo) & (g8.rG < hi)]
                bins[f"{lo}-{hi}"] = dict(n=int(len(mb)), dr_abs=float(np.abs(mb.dr).mean()) if len(mb) else None,
                                          nn_dr_median_label8=float(np.nanmedian(ub.nn_dr)) if len(ub) and np.isfinite(ub.nn_dr).any() else None,
                                          rec8_2=float(ub.ok2.mean()) if len(ub) else None)
            o["bins"] = bins
            v = m[np.isfinite(m.vgx) & np.isfinite(m.tvx)]
            if len(v):
                e = np.hypot(v.tvx - v.vgx, v.tvy - v.vgy).values
                mov = np.hypot(v.vgx, v.vgy).values >= MOVE_TH
                o["ave"] = list(T.bootstrap_ci(e, v.scene.values))
                o["ave_moving"] = list(T.bootstrap_ci(e[mov], v.scene.values[mov])) if mov.any() else None
                o["ave_static"] = float(e[~mov].mean()) if (~mov).any() else None
        out[ck] = o
    return out


def paired_delta(rg_a, rg_b, key="ave", moving=None, n=1000, seed=20261201):
    """같은 GT 물체(token, gidx)가 두 교사 모두 2 m 짝일 때 오차 차(b − a) 평균과 장면 붓스트랩 구간·상대 변화."""
    import pandas as pd
    A = pd.DataFrame(rg_a); B = pd.DataFrame(rg_b)
    A = A[A.ok2]; B = B[B.ok2]
    M = A.merge(B, on=["token", "gidx"], suffixes=("_a", "_b"))
    M = M[np.isfinite(M.vgx_a) & np.isfinite(M.tvx_a) & np.isfinite(M.tvx_b)] if key == "ave" else M
    if moving is not None:
        mv = np.hypot(M.vgx_a, M.vgy_a) >= MOVE_TH
        M = M[mv if moving else ~mv]
    if key == "ave":
        ea = np.hypot(M.tvx_a - M.vgx_a, M.tvy_a - M.vgy_a).values; eb = np.hypot(M.tvx_b - M.vgx_a, M.tvy_b - M.vgy_a).values
    else:
        ea = np.abs(M.dr_a.values); eb = np.abs(M.dr_b.values)
    if len(M) == 0:
        return dict(n=0)
    d = eb - ea
    m, lo, hi, nn = T.bootstrap_ci(d, M.scene_a.values, n=n, seed=seed)
    return dict(n=int(nn), mean_a=float(ea.mean()), mean_b=float(eb.mean()), delta=m, ci=[lo, hi], rel=float(eb.mean() / ea.mean() - 1))


def paired_ratio_delta(rows_a, rows_b, col, scene_col="scene", n=1000, seed=20261201):
    """표본 단위 비율 지표의 차(b − a) 장면 붓스트랩. rows: DataFrame(표본별 num, den)."""
    sa = rows_a.groupby(scene_col)[[col + "_num", col + "_den"]].sum(); sb = rows_b.groupby(scene_col)[[col + "_num", col + "_den"]].sum()
    sc = sa.index.intersection(sb.index)
    sa, sb = sa.loc[sc], sb.loc[sc]
    rng = np.random.default_rng(seed); idx = rng.integers(0, len(sc), size=(n, len(sc)))
    ra = sa.values[idx].sum(1); rb = sb.values[idx].sum(1)
    bs = rb[:, 0] / rb[:, 1] - ra[:, 0] / ra[:, 1]
    d = sb.values.sum(0); c = sa.values.sum(0)
    return dict(delta=float(d[0] / d[1] - c[0] / c[1]), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])


# ------------------------------------------------------------------ 현 교사(v2 문법) 답 → 물체
def v2_objects(parsed_objects):
    out = []
    for o in parsed_objects:
        mv = o["motion"]
        if mv == "na":
            v, moving = None, None
        elif mv == "static":
            v, moving = (0.0, 0.0), False
        else:
            u = T.sec_unit(o["vel_sector"]); v = (float(o["speed"] * u[0]), float(o["speed"] * u[1])); moving = True
        out.append(dict(cls=o["name"], x=float(o["lat"]), y=float(o["lon"]), v=v, moving=moving))
    return out


def load_current_teacher_train(tokens):
    """현 교사 탐욕 답(캐시 색인, fold 밖 생성). train 표본만."""
    import common_v2 as C2
    tokens = set(tokens); out = {}
    for f in ("teacher_A.jsonl", "teacher_B.jsonl"):
        for line in open(os.path.join(ROOT, "data/nuscenes/laq_cache/_index", f)):
            k = line.find('"token": "'); t = line[k + 10:k + 42]
            if t not in tokens:
                continue
            r = json.loads(line)
            if not r["part"].startswith("train"):
                raise RuntimeError(f"{t}: train 표본인데 part={r['part']}")
            out[t] = v2_objects(C2.parse_answer(r["gen_text"])["objects"])
    return out
