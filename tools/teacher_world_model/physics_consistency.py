# 수정(2026-11-25): 사용자 지시 "언어 세계 모델 확장 — (2) 물리 일관성 검증" — 새 파일(CPU 전용).
"""현 교사(2B) 답의 운동 수치가 물리적으로 일관적인지, 등속 외삽 너머의 정보가 있는지 잰다.
지표 정의는 docs/teacher_world_model_ext_20261125.md §2(사전 등록) — 여기 상수는 그 표와 같다.

입력: train info pkl, 교사 답(data/nuscenes/laq_cache/_index/teacher_{A,B}.jsonl, fold 밖 생성), 정답 라벨
      (data/vla_teacher/v2/teacher_gt_train.jsonl), nuScenes 지도 확장(K7).
출력: --out JSON(주 = train 부분집합 stride 4, 재현 = train 나머지, fold 별) + --stats_out(train 나머지에서 잰 교사 위치 오차 통계 —
      teacher_future_splat 의 시점별 불확실성·존재 확률; 관문 평가 집합(부분집합)과 겹치지 않는다).
사용: PYTHONPATH=. python tools/teacher_world_model/physics_consistency.py --out results/teacher_world_model_20261125/physics_consistency.json
"""
import argparse
import json
import math
import os
import pickle
import sys
import time
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools/vla_teacher"))
sys.path.insert(0, ROOT)
import common_v2 as C2  # noqa: E402

VEH = ("car", "truck", "bus", "trailer", "construction_vehicle")
TWO = ("motorcycle", "bicycle")
PED = ("pedestrian",)
FIXED = ("barrier", "traffic_cone")
CLASSES = VEH + TWO + PED + FIXED
A_MAX = {**{c: 6.0 for c in VEH + TWO}, "pedestrian": 3.0}
R_MIN = {"car": 5.0, "truck": 10.0, "bus": 10.0, "trailer": 10.0, "construction_vehicle": 10.0,
         "motorcycle": 2.5, "bicycle": 2.5}
LAT_ACC_MAX = 4.0
MATCH_R = 2.0
SEC_DEG = {"front": 0, "front-right": 45, "right": 90, "back-right": 135, "back": 180, "back-left": 225,
           "left": 270, "front-left": 315}
SEC_IDX = {k: i for i, k in enumerate(["front", "front-right", "right", "back-right", "back", "back-left", "left", "front-left"])}
N_BOOT = 1000


def unit(sec):
    b = math.radians(SEC_DEG[sec])
    return np.array([math.sin(b), math.cos(b)])


def ang(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-9 or nb < 1e-9:
        return float("nan")
    return math.degrees(math.acos(float(np.clip(a @ b / (na * nb), -1, 1))))


def greedy(d, thr):
    pairs = []
    if d.size == 0:
        return pairs
    ui, uj = set(), set()
    for f in np.argsort(d, axis=None):
        i, j = np.unravel_index(f, d.shape)
        if d[i, j] > thr:
            break
        if i in ui or j in uj:
            continue
        ui.add(i); uj.add(j); pairs.append((int(i), int(j)))
    return pairs


def quat_R(q):
    from pyquaternion import Quaternion
    return Quaternion(q).rotation_matrix


def lidar2global(info):
    R = quat_R(info["ego2global_rotation"]) @ quat_R(info["lidar2ego_rotation"])
    t = quat_R(info["ego2global_rotation"]) @ np.asarray(info["lidar2ego_translation"]) + np.asarray(info["ego2global_translation"])
    return R, t


def to_global(info, xy):
    R, t = lidar2global(info)
    p = np.concatenate([np.asarray(xy, float).reshape(-1, 2), np.zeros((len(np.asarray(xy).reshape(-1, 2)), 1))], 1)
    return (p @ R.T + t)[:, :2]


def from_global_to(info, g):
    """전역 xy(z = 이 프레임 라이다 높이 근사) → 이 표본 라이다 xy."""
    R, t = lidar2global(info)
    g = np.asarray(g, float).reshape(-1, 2)
    p = np.concatenate([g, np.full((len(g), 1), t[2])], 1)
    return ((p - t) @ R)[:, :2]


def obj_rec(o):
    fut = o["fut"]
    full = all(p is not None for p in fut)
    return dict(name=o["name"], pos=np.array([o["lat"], o["lon"]]), l=o["length"], w=o["width"], heading=o["heading"],
                moving=o["motion"] == "moving", sec=o.get("vel_sector"), v=o.get("speed"),
                fut=np.array(fut, float) if full else None)


def load_teacher():
    out = {}
    for f in ("teacher_A.jsonl", "teacher_B.jsonl"):
        for line in open(os.path.join(ROOT, "data/nuscenes/laq_cache/_index", f)):
            r = json.loads(line)
            if not r["part"].startswith("train"):
                continue
            p = C2.parse_answer(r["gen_text"])         # 실패 시 예외(캐시 parse_ok 전부 참)
            out[r["token"]] = (r["teacher"], [obj_rec(o) for o in p["objects"]])
    return out


def load_labels():
    out = {}
    for line in open(os.path.join(ROOT, "data/vla_teacher/v2/teacher_gt_train.jsonl")):
        r = json.loads(line)
        p = C2.parse_answer(r["answer"])
        tg = r["targets"]["objects"]
        if len(tg) != len(p["objects"]):
            raise RuntimeError(f"{r['token']}: 라벨 칸 수 불일치")
        objs = []
        for o, t in zip(p["objects"], tg):
            if abs(o["lat"] - t["lat"]) > 1e-6 or abs(o["lon"] - t["lon"]) > 1e-6:
                raise RuntimeError(f"{r['token']}: 라벨 칸 순서 불일치")
            rec = obj_rec(o); rec["inst"] = int(t["instance_ind"]); objs.append(rec)
        out[r["token"]] = objs
    return out


class MapIndex:
    def __init__(self, dataroot):
        from nuscenes.map_expansion.map_api import NuScenesMap
        from shapely.ops import unary_union
        from shapely.prepared import prep
        self.drv, self.lane = {}, {}
        for loc in ("boston-seaport", "singapore-hollandvillage", "singapore-onenorth", "singapore-queenstown"):
            nm = NuScenesMap(dataroot=dataroot, map_name=loc)
            polys = [nm.extract_polygon(t) for r in nm.drivable_area for t in r["polygon_tokens"]]
            self.drv[loc] = prep(unary_union([p.buffer(0) for p in polys]))
            lp = [nm.extract_polygon(r["polygon_token"]) for r in nm.lane + nm.lane_connector]
            self.lane[loc] = prep(unary_union([p.buffer(0) for p in lp]))

    def test(self, loc, g):
        from shapely.geometry import Point
        return (np.array([self.drv[loc].contains(Point(*q)) for q in g]),
                np.array([self.lane[loc].contains(Point(*q)) for q in g]))


def gt_pool(info):
    gb = np.asarray(info["gt_boxes"]); gn = np.asarray(info["gt_names"])
    keep = np.isin(gn, CLASSES) & (np.linalg.norm(gb[:, :2], axis=1) <= C2.OBJ_RANGE) & (np.asarray(info["num_lidar_pts"]) > 0)
    return np.where(keep)[0]


def match_teacher(info, objs):
    """교사 칸 → GT 색인(2 m 탐욕 1:1, 클래스 무관 — lang_distill_study §4 와 같은 규칙). 없으면 -1."""
    idx = gt_pool(info)
    m = [-1] * len(objs)
    if len(objs) and len(idx):
        P = np.stack([o["pos"] for o in objs])
        d = np.linalg.norm(P[:, None] - np.asarray(info["gt_boxes"])[idx, None, :2].transpose(1, 0, 2), axis=2)
        for i, j in greedy(d, MATCH_R):
            m[i] = int(idx[j])
    return m


# ------------------------------------------------------------------ 지표(물체 단위 행)
def intrinsic_rows(o):
    """K1–K4: 칸 하나의 값(dict) — 해당 없으면 키 없음."""
    r = {}
    c = o["name"]
    if c in FIXED:
        return r
    if not o["moving"]:
        if o["fut"] is not None:
            r["static_d3_gt1"] = float(np.linalg.norm(o["fut"][2]) > 1.0)
        return r
    if o["fut"] is None or o["v"] is None:
        return r
    d = o["fut"]; v = o["v"]; u = unit(o["sec"])
    if v >= 1.0:
        e = abs(np.linalg.norm(d[0]) - v) / v
        r["k1_rel"] = e; r["k1_gt50"] = float(e > 0.5)
    if np.linalg.norm(d[0]) >= 1.0:
        a = ang(d[0], u)
        r["k2_ang"] = a; r["k2_le30"] = float(a <= 30); r["k2_gt90"] = float(a > 90)
    if c in VEH and o["heading"] is not None:
        dh = abs(SEC_IDX[o["heading"]] - SEC_IDX[o["sec"]]) % 8
        dh = min(dh, 8 - dh)
        r["k2_head_eq"] = float(dh == 0); r["k2_head_opp"] = float(dh == 4)
    P = np.concatenate([np.zeros((1, 2)), d], 0)
    V = np.diff(P, axis=0)                        # v01, v12, v23 (m/s, 1 s 간격)
    A = np.diff(V, axis=0)                        # a1, a2
    J = A[1] - A[0]
    an = np.linalg.norm(A, axis=1)
    r["k3_amax"] = float(an.max()); r["k3_jerk"] = float(np.linalg.norm(J))
    r["k3_aviol"] = float(an.max() > A_MAX[c])
    if np.linalg.norm(V[0]) >= 0.5:
        h = V[0] / np.linalg.norm(V[0])
        r["k3_reverse"] = float(min(V[1] @ h, V[2] @ h) < -0.5)
    r["k3_linear"] = float(np.linalg.norm(d[2] - 3 * d[0]) < 0.3)
    if c in R_MIN:
        viol = 0.0; kmax = 0.0; seen = False
        for s in range(2):
            l0, l1 = np.linalg.norm(V[s]), np.linalg.norm(V[s + 1])
            if l0 >= 1.0 and l1 >= 1.0:
                seen = True
                dth = math.radians(ang(V[s], V[s + 1]))
                kap = dth / (0.5 * (l0 + l1)); lat = 0.5 * (l0 + l1) * dth
                kmax = max(kmax, kap)
                viol = max(viol, float(kap > 1.0 / R_MIN[c] or lat > LAT_ACC_MAX))
        if seen:
            r["k4_kappa"] = kmax; r["k4_viol"] = viol
    return r


def cv_fut(o):
    if not o["moving"] or o["v"] is None:
        return np.zeros((3, 2))
    return np.outer(np.arange(1, 4), o["v"] * unit(o["sec"]))


# ------------------------------------------------------------------ 붓스트랩
def boot_mean(vals, scenes, rng_seed=0):
    vals = np.asarray(vals, float); scenes = np.asarray(scenes)
    if len(vals) == 0:
        return None
    us, inv = np.unique(scenes, return_inverse=True)
    S = np.bincount(inv, weights=vals, minlength=len(us)); N = np.bincount(inv, minlength=len(us))
    rng = np.random.default_rng(rng_seed)
    bm = []
    for _ in range(N_BOOT):
        b = rng.integers(0, len(us), len(us))
        bm.append(S[b].sum() / max(N[b].sum(), 1))
    return dict(n=int(len(vals)), mean=float(vals.mean()), median=float(np.median(vals)),
                ci95=[float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))])


def boot_diff(va, sa, vb, sb, rng_seed=0):
    """두 집단(같은 장면 집합에서 뽑은) 평균 차 a − b 의 장면 붓스트랩 구간."""
    va, vb = np.asarray(va, float), np.asarray(vb, float)
    if len(va) == 0 or len(vb) == 0:
        return None
    us = np.unique(np.concatenate([np.asarray(sa), np.asarray(sb)]))
    ix = {s: i for i, s in enumerate(us)}
    ia = np.array([ix[s] for s in sa]); ib = np.array([ix[s] for s in sb])
    SA = np.bincount(ia, weights=va, minlength=len(us)); NA = np.bincount(ia, minlength=len(us))
    SB = np.bincount(ib, weights=vb, minlength=len(us)); NB = np.bincount(ib, minlength=len(us))
    rng = np.random.default_rng(rng_seed)
    bd = []
    for _ in range(N_BOOT):
        b = rng.integers(0, len(us), len(us))
        bd.append(SA[b].sum() / max(NA[b].sum(), 1) - SB[b].sum() / max(NB[b].sum(), 1))
    return dict(diff=float(va.mean() - vb.mean()), ci95=[float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--stats_out", default="results/teacher_world_model_20261125/teacher_error_stats_trainrest.json")
    ap.add_argument("--infos", default="data/infos/nuscenes_infos_train.pkl")
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--no_map", action="store_true", help="K7 생략(도구 시험 전용 — 결과에 표시)")
    ap.add_argument("--max_scenes", type=int, default=0, help=">0 이면 처음 N 장면만(도구 시험 전용 — 결과에 표시)")
    a = ap.parse_args()
    t0 = time.time()
    infos = pickle.load(open(a.infos, "rb"))["infos"]
    from tools.select_splat_rescore import subset_indices
    sub = set(subset_indices(infos, a.stride))
    if a.max_scenes:
        sc = []
        for inf in infos:
            if inf["scene_token"] not in sc:
                sc.append(inf["scene_token"])
        keep_sc = set(sc[:a.max_scenes])
        rng_idx = [i for i in range(len(infos)) if infos[i]["scene_token"] in keep_sc]
    else:
        rng_idx = list(range(len(infos)))
    T = load_teacher(); L = load_labels()
    print(f"[적재] 교사 {len(T)} 라벨 {len(L)} ({time.time() - t0:.0f}s)", flush=True)
    MI = None if a.no_map else MapIndex(os.path.join(ROOT, "data/nuscenes"))
    print(f"[지도] ({time.time() - t0:.0f}s)", flush=True)

    # 표본별 준비: 교사 칸의 GT instance, 라벨 칸 instance
    per = {}
    for i in rng_idx:
        info = infos[i]
        tk = info["token"]
        if tk not in T or tk not in L:
            raise RuntimeError(f"{tk}: 교사/라벨 답 없음")
        fold, tobjs = T[tk]
        m = match_teacher(info, tobjs)
        inst = list(info["instance_inds"])
        for o, j in zip(tobjs, m):
            o["inst"] = inst[j] if j >= 0 else -1; o["gt_j"] = j
        per[i] = dict(T=tobjs, L=L[tk], fold=fold)

    groups = {"sub": [i for i in rng_idx if i in sub], "rest": [i for i in rng_idx if i not in sub]}
    for f in ("A", "B"):
        groups[f"sub_teacher{f}"] = [i for i in groups["sub"] if per[i]["fold"] == f]

    # 시간 이웃(같은 장면, 시각 차 ≈ k s)
    def neighbor(i, dt_s):
        sc = infos[i]["scene_token"]; t = infos[i]["timestamp"] / 1e6
        for j in range(i + 1, min(i + 16, len(infos))):
            if infos[j]["scene_token"] != sc:
                return None
            dt = infos[j]["timestamp"] / 1e6 - t
            if abs(dt - dt_s) <= 0.15:
                return j
            if dt > dt_s + 0.15:
                return None
        return None

    # 교사 오차 통계용(train 나머지): 시점별 위치 오차(정적/이동), 존재 확률(정밀도@2 m) 클래스별
    err_stats = defaultdict(list); prec = defaultdict(lambda: [0, 0])

    results = {}
    for gname, idxs in groups.items():
        rows = defaultdict(lambda: defaultdict(lambda: ([], [])))   # rows[src][metric] = (vals, scenes)

        def add(src, k, v, sc):
            rows[src][k][0].append(v); rows[src][k][1].append(sc)
        for i in idxs:
            info = infos[i]; sc = info["scene_token"]; P = per[i]
            for src in ("T", "L"):
                for o in P[src]:
                    for k, v in intrinsic_rows(o).items():
                        add(src, k, v, sc)
            # K8 — 교사 칸 ↔ GT 짝, GT 이동·미래 완전
            fut = np.asarray(info["gt_agent_fut_trajs"]); fm = np.asarray(info["gt_agent_fut_masks"])
            gv = np.asarray(info["gt_velocity"])
            for src in ("T", "L"):
                for o in P[src]:
                    j = o["gt_j"] if src == "T" else (list(info["instance_inds"]).index(o["inst"]) if o["inst"] in info["instance_inds"] else -1)
                    if j < 0 or o["fut"] is None or not fm[j][:6].all() or not np.isfinite(gv[j]).all():
                        continue
                    if np.linalg.norm(gv[j]) < 0.5 or o["name"] in FIXED:
                        continue
                    cum = np.cumsum(fut[j][:6], 0); d1s, d3s = cum[1], cum[5]
                    d = o["fut"]
                    add(src, "k8_e3_answer", float(np.linalg.norm(d[2] - d3s)), sc)
                    add(src, "k8_e3_owncv", float(np.linalg.norm(cv_fut(o)[2] - d3s)), sc)
                    add(src, "k8_e3_lin1s", float(np.linalg.norm(3 * d[0] - d3s)), sc)
                    add(src, "k8_e3_oraclecv", float(np.linalg.norm(3 * gv[j] - d3s)), sc)
                    add(src, "k8_e1_answer", float(np.linalg.norm(d[0] - d1s)), sc)
                    add(src, "k8_e1_owncv", float(np.linalg.norm(cv_fut(o)[0] - d1s)), sc)
                    rs = d3s - 3 * d1s
                    if np.linalg.norm(rs) >= 2.0:
                        rt = d[2] - 3 * d[0]
                        cs = float(rt @ rs / (np.linalg.norm(rt) * np.linalg.norm(rs))) if np.linalg.norm(rt) > 1e-9 else 0.0
                        add(src, "k8_man_cos", cs, sc)
                        add(src, "k8_man_hit", float(np.linalg.norm(rt) >= 1.0 and cs > 0), sc)
                        add(src, "k8_man_e3_answer", float(np.linalg.norm(d[2] - d3s)), sc)
                        add(src, "k8_man_e3_lin1s", float(np.linalg.norm(3 * d[0] - d3s)), sc)
            # K5 — 프레임 간
            for k in (1, 2, 3):
                j = neighbor(i, float(k))
                if j is None:
                    continue
                nxt = per.get(j)
                if nxt is None:
                    continue
                for src in ("T", "L"):
                    later = {o["inst"]: o for o in nxt[src] if o["inst"] >= 0}
                    for o in P[src]:
                        if o["inst"] < 0 or o["inst"] not in later or o["fut"] is None or o["name"] in FIXED:
                            continue
                        q = later[o["inst"]]["pos"]
                        mv = "mov" if o["moving"] else "sta"
                        for nm_, d in (("answer", o["fut"][k - 1]), ("cv", cv_fut(o)[k - 1]), ("lin1s", k * o["fut"][0]), ("still", np.zeros(2))):  # 수정(2026-11-25): 검토 A — 구간 양자화 없는 선형 연장 비교 추가
                            g = to_global(info, o["pos"] + d)
                            pj = from_global_to(infos[j], g)[0]
                            add(src, f"k5_{k}s_{mv}_{nm_}", float(np.linalg.norm(pj - q)), sc)
                        if src == "T":
                            gj = later[o["inst"]]["gt_j"]
                            if gj >= 0:
                                add(src, f"k5_{k}s_{mv}_floor", float(np.linalg.norm(np.asarray(infos[j]["gt_boxes"])[gj, :2] - q)), sc)
            # K6 — 연속 표본
            j = neighbor(i, 0.5)
            if j is not None and j in per:
                dtt = (infos[j]["timestamp"] - info["timestamp"]) / 1e6
                for src in ("T", "L"):
                    later = {o["inst"]: o for o in per[j][src] if o["inst"] >= 0}
                    for o in P[src]:
                        if o["inst"] < 0 or o["inst"] not in later:
                            continue
                        q = later[o["inst"]]
                        add(src, "k6_size", abs(q["l"] - o["l"]) + abs(q["w"] - o["w"]), sc)
                        if o["v"] is not None and q["v"] is not None and o["name"] not in FIXED:
                            add(src, "k6_dv_acc", abs(q["v"] - o["v"]) / dtt, sc)
                        if o["name"] in VEH and o["moving"] and q["moving"] and o["heading"] and q["heading"]:
                            add(src, "k6_head_change", float(o["heading"] != q["heading"]), sc)
            # K7 — 지도
            if MI is not None:
                loc = info["map_location"]
                for src in ("T", "L"):
                    for o in P[src]:
                        if o["name"] not in VEH or not o["moving"] or o["fut"] is None:
                            continue
                        g0 = to_global(info, o["pos"])
                        on0, _ = MI.test(loc, g0)
                        if not on0[0]:
                            continue
                        for nm_, F in (("answer", o["fut"]), ("cv", cv_fut(o))):
                            g = to_global(info, o["pos"][None] + F)
                            dv, ln = MI.test(loc, g)
                            for k in range(3):
                                add(src, f"k7_{k + 1}s_{nm_}_drivable", float(dv[k]), sc)
                                add(src, f"k7_{k + 1}s_{nm_}_lane", float(ln[k]), sc)
            # 교사 오차 통계(train 나머지만)
            if gname == "rest":
                gb = np.asarray(info["gt_boxes"])
                for o in P["T"]:
                    prec[o["name"]][1] += 1
                    if o["gt_j"] < 0:
                        continue
                    prec[o["name"]][0] += 1
                    j = o["gt_j"]
                    mv = "mov" if o["moving"] else "sta"
                    err_stats[f"{mv}_t0"].append(o["pos"] - gb[j, :2])
                    if o["fut"] is not None and fm[j][:6].all():
                        cum = np.cumsum(fut[j][:6], 0)
                        for k in (1, 2, 3):
                            err_stats[f"{mv}_t{k}"].append(o["pos"] + o["fut"][k - 1] - (gb[j, :2] + cum[2 * k - 1]))
        # 요약
        summ = {}
        for src in ("T", "L"):
            summ[src] = {k: boot_mean(*v) for k, v in sorted(rows[src].items())}
        comp = {}
        for k in sorted(set(rows["T"]) & set(rows["L"])):
            comp[k] = boot_diff(rows["T"][k][0], rows["T"][k][1], rows["L"][k][0], rows["L"][k][1])
        # K8 짝 비교(같은 물체): 답 − 자신의 CV, 답 − 1 s 선형 연장
        paired = {}
        for src in ("T", "L"):
            for base in ("owncv", "lin1s", "oraclecv"):
                va = np.array(rows[src]["k8_e3_answer"][0]) - np.array(rows[src][f"k8_e3_{base}"][0])
                paired[f"{src}_e3_answer_minus_{base}"] = boot_mean(va, rows[src]["k8_e3_answer"][1])
            if rows[src]["k8_man_e3_answer"][0]:
                va = np.array(rows[src]["k8_man_e3_answer"][0]) - np.array(rows[src]["k8_man_e3_lin1s"][0])
                paired[f"{src}_maneuver_e3_answer_minus_lin1s"] = boot_mean(va, rows[src]["k8_man_e3_answer"][1])
        # K5 짝 비교(같은 물체): 답 − CV, 답 − 정지
        for k in (1, 2, 3):
            for mv in ("mov", "sta"):
                ka = f"k5_{k}s_{mv}_answer"
                for base in ("cv", "lin1s", "still"):
                    kb = f"k5_{k}s_{mv}_{base}"
                    if rows["T"][ka][0]:
                        va = np.array(rows["T"][ka][0]) - np.array(rows["T"][kb][0])
                        paired[f"T_{ka}_minus_{base}"] = boot_mean(va, rows["T"][ka][1])
        results[gname] = dict(n_samples=len(idxs), teacher=summ["T"], label=summ["L"], teacher_minus_label=comp, paired=paired)
        print(f"[{gname}] 표본 {len(idxs)} ({time.time() - t0:.0f}s)", flush=True)

    meta = dict(infos=a.infos, stride=a.stride, no_map=a.no_map, max_scenes=a.max_scenes, smoke=bool(a.no_map or a.max_scenes),
                consts=dict(A_MAX=A_MAX, R_MIN=R_MIN, LAT_ACC_MAX=LAT_ACC_MAX, MATCH_R=MATCH_R, N_BOOT=N_BOOT),
                note="교사 답은 모두 fold 밖 생성(train.A ← 교사 B, train.B ← 교사 A). val 미사용.",
                # 수정(2026-11-25): 검토 A — 차이 해석 주의
                caution=("teacher_minus_label 은 모집단이 다르다(교사 행 = 교사 칸 전부 또는 GT 짝지어진 칸만, 라벨 행 = 정답 칸; K5 는 교사가 자신의 "
                         "다음 위치(잡음 약 1 m)와, 라벨은 GT 와 비교). 표에 차이로 싣지 말 것 — 같은 물체 짝 비교는 paired 만. "
                         "boot_mean 의 ci95 는 평균의 구간이다(median 옆에 있어도 중앙값 구간이 아님). 'own CV' 는 8 구간 중심 방향이라 "
                         "양자화 손해가 섞인다 — 등속 너머 정보 판정은 lin1s(k·d1) 기준으로 한다."))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(dict(meta=meta, results=results), open(a.out, "w"), indent=1, ensure_ascii=False)
    # 교사 오차 통계(train 나머지) — 축별 표준편차 σ = sqrt(mean ‖e‖² / 2), 정밀도@2 m
    st = {}
    for k, v in err_stats.items():
        e = np.stack(v)
        st[k] = dict(n=int(len(e)), sigma_axis=float(np.sqrt((e ** 2).sum(1).mean() / 2)),
                     median_norm=float(np.median(np.linalg.norm(e, axis=1))), bias=e.mean(0).tolist())
    pr = {c: dict(n=n, precision_2m=(m / n if n else None)) for c, (m, n) in prec.items()}
    if not a.max_scenes:
        json.dump(dict(split="train 나머지(부분집합 stride %d 밖)" % a.stride, stride=a.stride, pos_error=st, presence=pr,
                       smoke=meta["smoke"]), open(a.stats_out, "w"), indent=1, ensure_ascii=False)
    print(f"[완료] {a.out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
