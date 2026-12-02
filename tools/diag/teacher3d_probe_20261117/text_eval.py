# 수정(2026-11-17): 교사 생성 문장의 3D 정확도 — val 전체(6,019) 교사 생성 Objects 줄을 파싱해 GT 와 비교.
#   비교 기준(참고): 최종 학생 2단계(stage2_e3_nuim_ema) 검출 결과(results_nusc.json, 점수 ≥ 0.3)를 같은 방식으로 채점.
#   CPU 전용·읽기 전용. 출력 results/diag_teacher3d_probe_20261117/text_eval.json
import ast, json, pickle, sys
import numpy as np
from scipy.optimize import linear_sum_assignment
from pyquaternion import Quaternion

ROOT = "/home1/irteam/data-vol1/src/HiP-AD_refactor"
OUT = f"{ROOT}/results/diag_teacher3d_probe_20261117"
sys.path.insert(0, f"{ROOT}/tools/vla_teacher"); sys.path.insert(0, f"{ROOT}/tools")
import common_v2 as C2  # noqa: E402
CLASSES = ["car", "truck", "construction_vehicle", "bus", "trailer", "barrier", "motorcycle", "bicycle", "pedestrian", "traffic_cone"]
SECT = ["front", "front-right", "right", "back-right", "back", "back-left", "left", "front-left"]
STUDENT = f"{ROOT}/evaluation/hipad_nusc_laq_v2_teacher_stage2_e3_nuim_ema/results_nusc.json"
BINS = [(0, 10), (10, 20), (20, 30), (30, 55)]


def teacher_xyv(objs):
    P, V, N = [], [], []
    for o in objs:
        if o.get("fut") and o["fut"][0] is not None:
            v = o["fut"][0]
        elif o.get("motion") == "moving" and o.get("speed") is not None:
            a = np.radians(45 * SECT.index(o["vel_sector"])); v = [o["speed"] * np.sin(a), o["speed"] * np.cos(a)]
        elif o.get("motion") == "static":
            v = [0.0, 0.0]
        else:
            v = [np.nan, np.nan]
        P.append([o["lat"], o["lon"]]); V.append(v); N.append(o["name"])
    return np.array(P).reshape(-1, 2), np.array(V, float).reshape(-1, 2), N


def student_lidar(dets, info):
    e2g_R = Quaternion(info["ego2global_rotation"]).rotation_matrix; e2g_t = np.array(info["ego2global_translation"])
    l2e_R = Quaternion(info["lidar2ego_rotation"]).rotation_matrix; l2e_t = np.array(info["lidar2ego_translation"])
    P, V, N = [], [], []
    for d in dets:
        if d["detection_score"] < 0.3:
            continue
        p = l2e_R.T @ (e2g_R.T @ (np.array(d["translation"]) - e2g_t) - l2e_t)
        v = l2e_R.T @ (e2g_R.T @ np.array([*d["velocity"], 0.0]))
        if np.hypot(p[0], p[1]) > 55:
            continue
        P.append(p[:2]); V.append(v[:2]); N.append(d["detection_name"])
    return np.array(P).reshape(-1, 2), np.array(V).reshape(-1, 2), N


def match(Pp, Pg, gate=2.0):
    if len(Pp) == 0 or len(Pg) == 0:
        return []
    D = np.linalg.norm(Pp[:, None] - Pg[None], axis=-1)
    r, c = linear_sum_assignment(D)
    return [(i, j, D[i, j]) for i, j in zip(r, c) if D[i, j] <= gate]


def main():
    infos = {i["token"]: i for i in pickle.load(open(f"{ROOT}/data/infos/nuscenes_fusion_infos_val.pkl", "rb"))["infos"]}
    gen = {}
    for t in "AB":
        for l in open(f"{ROOT}/data/nuscenes/laq_cache/_index/teacher_{t}.jsonl"):
            e = json.loads(l)
            if e["part"].startswith("val"):
                gen[e["token"]] = e["gen_text"]
    gtsel, gtans = {}, {}
    for l in open(f"{ROOT}/data/vla_teacher/v2/teacher_gt_val.jsonl"):
        r = json.loads(l); tg = r["targets"]
        tg = tg if isinstance(tg, dict) else ast.literal_eval(tg)
        gtsel[r["token"]] = [o["box_index"] for o in tg["objects"]]
        gtans[r["token"]] = r["answer"]
    stud = json.load(open(STUDENT))["results"]
    acc = {s: dict(n_pred=0, n_tp_all=0, sel_n=0, sel_hit=0, err=[], err_d=[], verr=[], verr0=[], spd=[], cls_ok=[],
                   mov_ok=[], sel_hit_bin=np.zeros(4), sel_n_bin=np.zeros(4), nn_err=[]) for s in ("teacher", "student", "teacher_shuffled", "gt_text_sanity")}
    toks = list(gen.keys()); shuf = {t: toks[(i + len(toks) // 2) % len(toks)] for i, t in enumerate(toks)}  # 다른 표본의 교사 문장(우연 기준선)
    for tok, text in gen.items():
        info = infos[tok]
        b = np.asarray(info["gt_boxes"], float); names = np.asarray(info["gt_names"]); vel = np.asarray(info["gt_velocity"], float)
        m = np.isin(names, CLASSES) & (np.asarray(info["num_lidar_pts"]) > 0) & (np.hypot(b[:, 0], b[:, 1]) <= 55)
        ia = np.where(m)[0]; Pg = b[ia, :2]
        sel = gtsel[tok]
        preds = dict(teacher=teacher_xyv(C2.parse_answer(text)["objects"]), student=student_lidar(stud[tok], info),
                     teacher_shuffled=teacher_xyv(C2.parse_answer(gen[shuf[tok]])["objects"]),
                     gt_text_sanity=teacher_xyv(C2.parse_answer(gtans[tok])["objects"]))
        for s, (Pp, Vp, Np) in preds.items():
            A = acc[s]
            A["n_pred"] += len(Pp)
            mm = match(Pp, Pg)
            A["n_tp_all"] += len(mm)
            if len(Pp) and len(Pg):
                A["nn_err"] += list(np.linalg.norm(Pp[:, None] - Pg[None], axis=-1).min(1))
            for i, j, d in mm:
                g = ia[j]; dist = np.hypot(*b[g, :2])
                A["err"].append(d); A["err_d"].append(dist)
                A["cls_ok"].append(Np[i] == names[g])
                if np.all(np.isfinite(vel[g])) and np.all(np.isfinite(Vp[i])):
                    A["verr"].append(np.linalg.norm(Vp[i] - vel[g])); A["verr0"].append(np.linalg.norm(vel[g]))
                    A.setdefault("gsp", []).append(float(np.linalg.norm(vel[g]))); A["spd"].append(abs(np.linalg.norm(Vp[i]) - np.linalg.norm(vel[g])))
                    A["mov_ok"].append((np.linalg.norm(Vp[i]) >= 0.5) == (np.linalg.norm(vel[g]) >= 0.5))
            # 재현율: GT 정답 문장에 선택된 객체(≤8)
            Ps = b[sel, :2]
            ms = match(Pp, Ps)
            A["sel_n"] += len(sel); A["sel_hit"] += len(ms)
            hit = {j for _, j, _ in ms}
            for j, g in enumerate(sel):
                dist = np.hypot(*b[g, :2]); k = min(int(np.searchsorted([10, 20, 30], dist, side="right")), 3)
                A["sel_n_bin"][k] += 1; A["sel_hit_bin"][k] += j in hit
    res = {}
    for s, A in acc.items():
        err, ed = np.array(A["err"]), np.array(A["err_d"])
        r = dict(n_samples=len(gen), preds_per_sample=A["n_pred"] / len(gen),
                 precision_2m_vs_all_gt=A["n_tp_all"] / max(A["n_pred"], 1),
                 recall_2m_of_gt_selected=A["sel_hit"] / A["sel_n"],
                 recall_2m_by_range={f"{a}-{b_}m": float(h / max(n, 1)) for (a, b_), h, n in zip(BINS, A["sel_hit_bin"], A["sel_n_bin"])},
                 center_err_matched_mean=float(err.mean()), center_err_matched_median=float(np.median(err)),
                 center_err_matched_by_range={f"{a}-{b_}m": float(err[(ed >= a) & (ed < b_)].mean()) for a, b_ in BINS},
                 nearest_gt_err_all_preds_median=float(np.median(A["nn_err"])),
                 class_acc_matched=float(np.mean(A["cls_ok"])),
                 vel_err_matched_mean=float(np.mean(A["verr"])), vel_err_zero_baseline_mean=float(np.mean(A["verr0"])),
                 vel_err_matched_median=float(np.median(A["verr"])), speed_abs_err_mean=float(np.mean(A["spd"])),
                 moving_static_acc=float(np.mean(A["mov_ok"])),
                 vel_err_moving_gt_mean=float(np.array(A["verr"])[np.array(A["gsp"]) >= 0.5].mean()),
                 vel_err_moving_gt_zero_baseline=float(np.array(A["verr0"])[np.array(A["gsp"]) >= 0.5].mean()),
                 n_matched_moving=int((np.array(A["gsp"]) >= 0.5).sum()), n_matched=len(err))
        res[s] = r
    json.dump(res, open(f"{OUT}/text_eval.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
