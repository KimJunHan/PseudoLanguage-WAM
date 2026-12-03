# 신규(2026-12-03 22시대): 사용자 승인 "1 번은 그렇게 하고" — C2 교사 기하 사전을 v4H 3D 회귀 머리(reghead)로 다시 만든다. CPU 전용, 기존 소스 무수정.
#   사전 등록 docs/c2_final_v4h_prereg_20261203.md 추가 등록 A1.
#   물체 칸 = reghead decoded (300, 23) 에서 점수 ≥ τ_T(그 fold 교사의 hold-out τ, results/teacher_v4h_20261203/tau_v4H_<T>.json, train 쪽에서 정한 값)
#     인 쿼리 중 점수 상위 8 개(점수 내림차순). 열 = 기존 tools/vla_teacher/geom/build_teacher_geom.py 규약 13 열(라이다 프레임):
#     x, y, length, width, cos(yaw), sin(yaw), 속력 |(vx, vy)|, dx1, dy1, dx2, dy2, dx3, dy3 — 1/2/3 s 누적 변위 = 머리 속도 × t(등속, 사용자 지정).
#     (yaw 규약: gt_boxes 열 6, 진행 방향 = (cos yaw, sin yaw) — val 400 표본 이동 차량에서 속도 방향과 코사인 0.999 확인.)
#   지도 16 열 = 없음(0, map_valid 거짓) — 추가 등록 A2(추론 경량화 A: 답 생성 없음 → 텍스트 지도 값 없음). map_cols()는 쓰지 않는다(기록용).
#   출력 1) <out>/teacher_geom_reghead.npz : tokens, obj (N,8,13), obj_valid, map (N,16), map_valid, obj_cls10 (N,8) int8(−1 빈 칸),
#          obj_score, obj_vel_head (N,8,2), teacher (N,), meta.  → 보정 칸 표(geom_calib/build_slots.py)와 보정 npz(final.py)의 입력.
#        2) <out>/teacher_geom_nusc_ggs.npz : GGS 프레임 16 열 형식(build_teacher_geom_nusc.encode 와 같은 열 규약; 운동 = 속력 ≥ 0.5 m/s 이동,
#          TTC 미상 4) → tools/nuscenes/ggs/calib_teacher_geom_nusc.py(무수정)의 --geom 입력(σ_r·σ_t·σ_fut·지도 보정 json).
#   교사 답·reghead 가 없는 token 은 예외(건너뛰지 않음).
#   사용: PYTHONPATH=. python tools/c2_final_v4h/geom/build_geom_reghead.py --cache_root data/nuscenes/laq_cache_v4h \
#           --tau_A results/teacher_v4h_20261203/tau_v4H_A.json --tau_B results/teacher_v4h_20261203/tau_v4H_B.json --out results/c2_final_v4h_20261203/geom
#         시험: --dry_gt (reghead 대신 GT 상자 + 잡음으로 만든 가짜 decoded, 지도는 --cache_root 색인 텍스트) — 결과 아님, 파이프라인 검사 전용.
import argparse
import json
import math
import os
import pickle
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools", "vla_teacher"))
sys.path.insert(0, os.path.join(ROOT, "tools", "nuscenes", "ggs"))
import common_v2 as C  # noqa: E402
from build_teacher_geom_nusc import TO_GGS, F_OBJ, F_MAP, l2g, encode  # noqa: E402

CLASSES = ["car", "truck", "construction_vehicle", "bus", "trailer", "barrier", "motorcycle", "bicycle", "pedestrian", "traffic_cone"]  # head_v4h.CLASSES
COLS = ["score", "cls", "x", "y", "z", "l", "w", "h", "yaw", "r_c", "r_near", "r_c_scale", "vx", "vy", "speed",
        "v_rad", "v_scale", "d1x", "d1y", "d2x", "d2y", "d3x", "d3y"]                                          # extract_cache_v4h.DECODED_COLS
CI = {c: i for i, c in enumerate(COLS)}
MOVE_TH = 0.5


def map_cols(p):
    m = p["map"] or {}
    vals = []
    num = lambda v: (float(v), True) if isinstance(v, (int, float)) else (0.0, False)  # noqa: E731
    pc = m.get("ped_crossing")
    vals.append(num(pc["dist"] if pc else None))
    vals.append(num(m.get("n_divider"))); vals.append(num(m.get("n_boundary")))
    for d in ("0", "10", "20"):
        ln = (m.get("lanes") or {}).get(d) or {}
        for kk in ("div_l", "div_r", "bnd_l", "bnd_r"):
            vals.append(num(ln.get(kk)))
    vals.append(num(m.get("free_dist")))
    assert len(vals) == 16
    return np.array([a for a, _ in vals], np.float32), np.array([b for _, b in vals], bool)


def select(dec, tau):
    """점수 ≥ τ 중 상위 8 개 → (obj (8,13), valid (8,), cls10 (8,), score (8,), vel (8,2))."""
    s = dec[:, CI["score"]]
    idx = np.where(s >= tau)[0]
    idx = idx[np.argsort(-s[idx], kind="stable")][:8]
    o = np.zeros((8, 13), np.float32); v = np.zeros(8, bool); c10 = np.full(8, -1, np.int8); sc = np.zeros(8, np.float32)
    vel = np.zeros((8, 2), np.float32)
    for k, q in enumerate(idx):
        d = dec[q]
        vx, vy = float(d[CI["vx"]]), float(d[CI["vy"]])
        y = float(d[CI["yaw"]])
        o[k] = [d[CI["x"]], d[CI["y"]], d[CI["l"]], d[CI["w"]], math.cos(y), math.sin(y), math.hypot(vx, vy),
                vx * 1, vy * 1, vx * 2, vy * 2, vx * 3, vy * 3]
        v[k] = True; c10[k] = int(round(float(d[CI["cls"]]))); sc[k] = d[CI["score"]]; vel[k] = (vx, vy)
    return o, v, c10, sc, vel


def ggs_rows(o, v, c10):
    """13 열 라이다 → GGS 16 열(build_teacher_geom_nusc.encode 열 규약)."""
    obj = np.zeros((8, F_OBJ)); obj[:, 6] = np.nan; obj[:, 8] = np.nan; obj[:, 9:15] = np.nan; obj[:, 15] = 4
    for k in np.where(v)[0]:
        x, y = l2g(o[k, 0], o[k, 1])
        hx, hy = l2g(o[k, 4], o[k, 5])                       # 진행 방향 벡터 GGS 프레임
        mot = 1 if o[k, 6] >= MOVE_TH else 0
        row = [1, TO_GGS[CLASSES[c10[k]]], x, y, o[k, 2], o[k, 3], math.atan2(hy, hx), mot, o[k, 6]]
        for j in range(3):
            row += list(l2g(o[k, 7 + 2 * j], o[k, 8 + 2 * j]))
        row += [4]
        obj[k] = row
    return obj


def dry_decoded(info, rng):
    """시험 전용: GT 상자 + 잡음(위치 0.3 + 0.02 r m, 속도 0.5 m/s) + 오검출 3 개."""
    b = np.asarray(info["gt_boxes"], float).reshape(-1, 7); nm = np.asarray(info["gt_names"]); vel = np.nan_to_num(np.asarray(info["gt_velocity"], float).reshape(-1, 2))
    keep = np.isin(nm, CLASSES) & (np.hypot(b[:, 0], b[:, 1]) <= 50)
    b, nm, vel = b[keep], nm[keep], vel[keep]
    D = np.zeros((300, 23), np.float32)
    n = min(len(b), 290)
    r = np.hypot(b[:n, 0], b[:n, 1])
    D[:n, CI["score"]] = rng.uniform(0.3, 0.95, n) * np.exp(-r / 80)
    D[:n, CI["cls"]] = [CLASSES.index(x) for x in nm[:n]]
    D[:n, CI["x"]] = b[:n, 0] + rng.normal(0, 0.3 + 0.02 * r); D[:n, CI["y"]] = b[:n, 1] + rng.normal(0, 0.3 + 0.02 * r)
    D[:n, CI["l"]] = b[:n, 3] * rng.uniform(0.9, 1.1, n); D[:n, CI["w"]] = b[:n, 4] * rng.uniform(0.9, 1.1, n)
    D[:n, CI["yaw"]] = b[:n, 6] + rng.normal(0, 0.1, n)
    D[:n, CI["vx"]] = vel[:n, 0] + rng.normal(0, 0.5, n); D[:n, CI["vy"]] = vel[:n, 1] + rng.normal(0, 0.5, n)
    D[n:n + 3, CI["score"]] = rng.uniform(0.0, 0.5, 3); D[n:n + 3, CI["x"]] = rng.uniform(-40, 40, 3); D[n:n + 3, CI["y"]] = rng.uniform(-40, 40, 3)
    D[n:n + 3, CI["cls"]] = 0; D[n:n + 3, CI["l"]] = 4.5; D[n:n + 3, CI["w"]] = 1.9
    return D


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_root", required=True)
    ap.add_argument("--tau_A", default=None); ap.add_argument("--tau_B", default=None)
    ap.add_argument("--tau_const", type=float, default=None, help="시험 전용 고정 τ")
    ap.add_argument("--pkls", default="data/infos/nuscenes_infos_train.pkl,data/infos/nuscenes_infos_val.pkl")
    ap.add_argument("--dry_gt", action="store_true")
    ap.add_argument("--only_index", action="store_true", help="시험: 색인에 있는 token 만(작은 캐시)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    if a.tau_const is not None:
        tau = {"A": a.tau_const, "B": a.tau_const}
    else:
        tau = {T: float(json.load(open(p))["tau"]) for T, p in (("A", a.tau_A), ("B", a.tau_B))}
    root = os.path.join(ROOT, a.cache_root) if not os.path.isabs(a.cache_root) else a.cache_root
    recs = {}
    for T in ("A", "B"):
        p = os.path.join(root, "_index", f"teacher_{T}.jsonl")
        if not os.path.exists(p):
            continue
        for line in open(p):
            if line.strip():
                d = json.loads(line)
                if d["token"] in recs:
                    raise RuntimeError(f"token 중복 {d['token']}")
                if d["teacher"] != T:
                    raise RuntimeError(f"색인 교사 불일치 {d['token']}")
                recs[d["token"]] = (T, d["part"], d["scene_token"], d.get("gen_text"))   # 수정(2026-12-03): 추론 경량화 A 색인에는 gen_text 없음(쓰지 않음)
    infos = {}
    for pk in a.pkls.split(","):
        for inf in pickle.load(open(os.path.join(ROOT, pk), "rb"))["infos"]:
            infos[inf["token"]] = inf
    want = sorted(recs) if a.only_index else sorted(infos)
    miss = [t for t in want if t not in recs]
    if miss:
        raise RuntimeError(f"교사 답 없는 token {len(miss)} 개, 예 {miss[:3]}")
    rng = np.random.default_rng(20261203)
    n = len(want)
    OBJ = np.zeros((n, 8, 13), np.float32); OV = np.zeros((n, 8), bool); MP = np.zeros((n, 16), np.float32); MV = np.zeros((n, 16), bool)
    C10 = np.full((n, 8), -1, np.int8); SC = np.zeros((n, 8), np.float32); VH = np.zeros((n, 8, 2), np.float32)
    GO = np.zeros((n, 8, F_OBJ), np.float32); GM = np.zeros((n, F_MAP), np.float32)
    TE = np.empty(n, "<U1"); PA = np.empty(n, "<U8"); SCN = np.empty(n, "<U32")
    if not a.dry_gt:
        import torch
    for i, t in enumerate(want):
        T, part, scene, txt = recs[t]
        if (T == "A") != part.endswith(".B"):
            raise RuntimeError(f"교차 적합 위반 {t} {T} {part}")
        # 수정(2026-12-03): 추론 경량화 A — 교사는 추론 때 18 층 순전파 1 회만(답 생성 없음)이라 텍스트 답의 지도 값은 쓸 수 없다.
        #   지도 16 열 = 0, map_valid = 거짓(지도 사전 없음; 디코더 teacher_field 는 유효 마스크로 지도 Gaussian 을 끈다). GGS 지도 17 열 = 지도 없음(mp[0] = 0).
        MP[i], MV[i] = 0.0, False
        GM[i] = np.nan; GM[i, 0] = 0.0
        if a.dry_gt:
            dec = dry_decoded(infos[t], rng)
        else:
            f = os.path.join(root, "reghead", t + ".pt")
            if not os.path.exists(f):
                raise RuntimeError(f"reghead 없음 {f}")
            dec = torch.load(f, map_location="cpu")["decoded"].numpy()
        if dec.shape != (300, 23) or not np.isfinite(dec).all():
            raise RuntimeError(f"decoded 이상 {t} {dec.shape}")
        OBJ[i], OV[i], C10[i], SC[i], VH[i] = select(dec, tau[T])
        GO[i] = ggs_rows(OBJ[i], OV[i], C10[i])
        TE[i], PA[i], SCN[i] = T, part, scene
        if i % 5000 == 0:
            print(f"{i}/{n} ({time.time() - t0:.0f}s)", flush=True)
    os.makedirs(os.path.join(ROOT, a.out), exist_ok=True)
    meta = dict(tau=tau, source=("dry_gt(시험 전용)" if a.dry_gt else f"{a.cache_root}/reghead decoded"), map="없음(추론 경량화 A)", n=n,
                rule="점수 ≥ τ 상위 8, 변위 = 머리 속도 × t(등속)", created=time.strftime("%Y-%m-%d %H:%M"))
    tok = np.array(want, "U32")
    np.savez(os.path.join(ROOT, a.out, "teacher_geom_reghead.npz"), tokens=tok, obj=OBJ, obj_valid=OV, map=MP, map_valid=MV, obj_cls10=C10,
             obj_score=SC, obj_vel_head=VH, teacher=TE, meta=np.array(json.dumps(meta, ensure_ascii=False)))
    np.savez_compressed(os.path.join(ROOT, a.out, "teacher_geom_nusc_ggs.npz"), tokens=tok, teacher=TE, part=PA, scene=SCN, obj=GO, mp=GM,
                        obj_cls10=C10, meta=json.dumps(meta, ensure_ascii=False))
    st = dict(n=n, n_obj_mean=float(OV.sum(1).mean()), n_obj0=int((OV.sum(1) == 0).sum()), map_valid=float(MV.mean()),
              score_mean=float(SC[OV].mean()) if OV.any() else None, cls_hist=np.bincount(C10[OV].astype(int), minlength=10).tolist(), seconds=time.time() - t0)
    json.dump(st, open(os.path.join(ROOT, a.out, "build_stats.json"), "w"), indent=1)
    print(json.dumps(st), "\nGEOM_BUILD_DONE", flush=True)


if __name__ == "__main__":
    main()
