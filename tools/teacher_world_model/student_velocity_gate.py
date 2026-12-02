# 수정(2026-11-26): 사용자 지시 "nuScenes 성능 향상이 우선 — 학생 확산 세계 모델 검토는 인지 먼저" — 새 파일(CPU).
"""판정 규칙 = docs/student_diffusion_world_model_20261126.md §3 G4(측정 전 등록).
proxy : 추적 상자(점수 ≥ 0.2, 재연결 ID)의 머리 속도와 같은 ID 직전 표본으로 낸 유한 차분 속도의 혼합 α 를 대리 mAVE 로 잰다(교차 맞춤).
apply : 고른 α 로 검출 json(results_nusc.json)의 속도를 바꾼 사본을 쓴다(추적 상자와 같은 상자만; 나머지는 그대로) → devkit 재채점은 별도.
사용:
  PYTHONPATH=. python tools/teacher_world_model/student_velocity_gate.py proxy --run results/nusc_trainsub/calib_s2_base --out <dir>
  PYTHONPATH=. python tools/teacher_world_model/student_velocity_gate.py apply --run ... --alpha A --out <dir>
"""
import argparse
import json
import os
import pickle
import sys

import numpy as np
from pyquaternion import Quaternion

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SUB_PKL = "results/nusc_trainsub/stride4/nuscenes_infos_train_s4.pkl"
ALPHAS = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
VEL_CLASSES = ["car", "truck", "bus", "trailer", "construction_vehicle", "pedestrian", "motorcycle", "bicycle"]   # devkit mAVE: barrier·cone 제외
N_BOOT = 1000


def load_infos():
    # 로컬 산출물(이 저장소의 info pkl) — 외부 입력 아님
    return pickle.load(open(os.path.join(ROOT, SUB_PKL), "rb"))["infos"]


def gt_global(info):
    """LiDAR 좌표 GT → 전역 (중심 xy, 속도 xy, 이름)."""
    l2e = Quaternion(info["lidar2ego_rotation"]); e2g = Quaternion(info["ego2global_rotation"])
    R = (e2g * l2e).rotation_matrix
    t = e2g.rotation_matrix @ np.asarray(info["lidar2ego_translation"]) + np.asarray(info["ego2global_translation"])
    b = np.asarray(info["gt_boxes"]); v = np.asarray(info["gt_velocity"], float)
    keep = (np.asarray(info["num_lidar_pts"]) + np.asarray(info["num_radar_pts"])) >= 1
    xy = (b[:, :3] @ R.T + t)[:, :2]
    vg = np.c_[v, np.zeros(len(v))] @ R.T
    return xy[keep], vg[keep, :2], np.asarray(info["gt_names"])[keep]


def fd_velocity(trk, infos):
    """같은 추적 ID 의 직전 표본 위치로 유한 차분. 반환 {(표본 토큰, 상자 번호): v_fd}."""
    by_scene = {}
    for i in infos:
        by_scene.setdefault(i["scene_token"], []).append(i)
    out = {}
    for sc, lst in by_scene.items():
        lst.sort(key=lambda x: x["timestamp"])
        last = {}   # id -> (timestamp, xy)
        for info in lst:
            ts = info["timestamp"] * 1e-6
            cur = {}
            for k, b in enumerate(trk[info["token"]]):
                tid = b["tracking_id"]; xy = np.asarray(b["translation"][:2])
                if tid in last:
                    t0, xy0 = last[tid]
                    dt = ts - t0
                    if 0.3 <= dt <= 0.7:
                        out[(info["token"], k)] = (xy - xy0) / dt
                cur[tid] = (ts, xy)
            last = cur   # 직전 표본에만 (한 표본 건너뛴 ID 는 쓰지 않는다)
    return out


def match(info_boxes, gxy, gname):
    """점수 순 탐욕, 같은 클래스, 중심 2 m. 반환 [(상자 번호, GT 번호)]."""
    order = np.argsort([-b["tracking_score"] for b in info_boxes], kind="stable")
    used = set(); pairs = []
    for k in order:
        b = info_boxes[k]
        if b["tracking_name"] not in VEL_CLASSES:
            continue
        c = [j for j in range(len(gxy)) if gname[j] == b["tracking_name"] and j not in used]
        if not c:
            continue
        d = np.linalg.norm(gxy[c] - np.asarray(b["translation"][:2]), axis=1)
        m = int(np.argmin(d))
        if d[m] <= 2.0:
            used.add(c[m]); pairs.append((int(k), c[m]))
    return pairs


def cmd_proxy(a):
    infos = load_infos()
    trk = json.load(open(os.path.join(ROOT, a.run, "eval/results_nusc_tracking_relink.json")))["results"]
    fd = fd_velocity(trk, infos)
    rows = []   # (장면, 클래스, 머리 v, fd v 또는 nan, gt v)
    for info in infos:
        gxy, gv, gn = gt_global(info)
        bx = trk[info["token"]]
        for k, j in match(bx, gxy, gn):
            if not np.isfinite(gv[j]).all():
                continue
            f = fd.get((info["token"], k))
            rows.append((info["scene_token"], bx[k]["tracking_name"], np.asarray(bx[k]["velocity"][:2]),
                         f if f is not None else np.full(2, np.nan), gv[j]))
    sc = np.array([r[0] for r in rows]); cl = np.array([r[1] for r in rows])
    vh = np.array([r[2] for r in rows]); vf = np.array([r[3] for r in rows]); vg = np.array([r[4] for r in rows])
    has = np.isfinite(vf).all(1)
    usc = list(dict.fromkeys(sc.tolist())); half = np.array([usc.index(x) % 2 for x in sc])

    def err(alpha):
        v = vh.copy(); v[has] = (1 - alpha) * vh[has] + alpha * vf[has]
        return np.linalg.norm(v - vg, axis=1)

    def mave(e, idx):
        return float(np.mean([e[idx & (cl == c)].mean() for c in VEL_CLASSES if (idx & (cl == c)).any()]))
    E = {al: err(al) for al in ALPHAS}
    allm = np.ones(len(rows), bool)
    res = dict(run=a.run, n_tp=len(rows), frac_with_fd=float(has.mean()),
               per_alpha={str(al): dict(mave=mave(E[al], allm), per_class={c: float(E[al][cl == c].mean()) for c in VEL_CLASSES if (cl == c).any()})
                          for al in ALPHAS})
    chosen = {}; e_f = E[0.0].copy()
    for h in (0, 1):
        al = min(ALPHAS, key=lambda x: mave(E[x], half == h))
        chosen[f"select_on_half{h}"] = al
        e_f[half != h] = E[al][half != h]
    base = mave(E[0.0], allm); cf = mave(e_f, allm)
    # 장면 붓스트랩: 클래스 평균 차
    rng = np.random.default_rng(0); members = {u: np.where(sc == u)[0] for u in usc}
    bd = []
    for _ in range(N_BOOT):
        ix = np.concatenate([members[usc[k]] for k in rng.integers(0, len(usc), len(usc))])
        m = np.zeros(len(rows), bool); cnt = np.bincount(ix, minlength=len(rows))
        # 가중 평균(중복 뽑기 반영)
        def wm(e):
            return float(np.mean([np.average(e[cl == c], weights=cnt[cl == c]) for c in VEL_CLASSES if cnt[cl == c].sum() > 0]))
        bd.append(wm(e_f) - wm(E[0.0]))
    res["crossfit"] = dict(chosen=chosen, base_mave=base, crossfit_mave=cf, rel_change=(cf - base) / base,
                           d_ci95=[float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))])
    res["alpha_all_train"] = min(ALPHAS, key=lambda x: mave(E[x], allm))
    res["proxy_PASS"] = bool((cf - base) / base <= -0.05 and res["crossfit"]["d_ci95"][1] < 0)
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, "proxy.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "per_alpha"}), "\n", {k: round(v["mave"], 4) for k, v in res["per_alpha"].items()})


def cmd_apply(a):
    infos = load_infos()
    trk = json.load(open(os.path.join(ROOT, a.run, "eval/results_nusc_tracking_relink.json")))["results"]
    fd = fd_velocity(trk, infos)
    det = json.load(open(os.path.join(ROOT, a.run, "eval/results_nusc.json")))
    n_ch = 0
    for info in infos:
        tok = info["token"]
        key = {}
        for k, b in enumerate(trk[tok]):
            key.setdefault((b["tracking_name"], tuple(np.round(b["translation"], 4))), []).append(k)
        for b in det["results"][tok]:
            ks = key.get((b["detection_name"], tuple(np.round(b["translation"], 4))))
            if not ks:
                continue
            if len(ks) > 1:
                raise RuntimeError(f"{tok}: 같은 위치·클래스 추적 상자 {len(ks)} 개 — 대응이 모호(조용히 넘기지 않음)")
            f = fd.get((tok, ks[0]))
            if f is not None:
                v = np.asarray(b["velocity"][:2]); b["velocity"] = ((1 - a.alpha) * v + a.alpha * f).tolist(); n_ch += 1
    os.makedirs(a.out, exist_ok=True)
    json.dump(det, open(os.path.join(a.out, "results_nusc.json"), "w"))
    print(f"속도 바꾼 검출 상자 {n_ch}, α {a.alpha}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("proxy", "apply"):
        p = sub.add_parser(n)
        p.add_argument("--run", required=True); p.add_argument("--out", required=True)
        if n == "apply":
            p.add_argument("--alpha", type=float, required=True)
    a = ap.parse_args()
    (cmd_proxy if a.cmd == "proxy" else cmd_apply)(a)


if __name__ == "__main__":
    main()
