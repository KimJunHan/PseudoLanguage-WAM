# 신규(2026-12-02): 교사 생성 Gaussian 미래 예측(docs/teacher_gaussian_perception_meanflow_20261202.md) — 교사 1/2/3 s 변위 답 정확도(train 만).
#   교사 칸(obj_xy_cal)을 GT 상자와 같은 클래스·2 m 안 탐욕 짝 → GT 미래 변위(gt_agent_fut_trajs 누적, 0.5 s 간격, 마스크 완비)와 비교.
#   후보: D = 교사 변위 답(dx1..dy3), CV = 교사 텍스트 속도 × t, Z = 0(정지). train 표본만(val 안 읽음).
import json, pickle, sys
import numpy as np

GEOM = "data/nuscenes/laq_cache/geom/teacher_geom_calib_20261201.npz"
OUT = sys.argv[1] if len(sys.argv) > 1 else "results/teacher_gauss_future_20261202/disp_accuracy_train.json"


def main():
    g = np.load(GEOM, allow_pickle=True)
    det = json.loads(str(g["meta"]))["det_classes"]
    inf = pickle.load(open("data/infos/nuscenes_infos_train.pkl", "rb"))["infos"]
    pos = {t: i for i, t in enumerate(g["tokens"])}
    errs = {k: {s: [] for s in (1, 2, 3)} for k in ("D", "CV", "Z", "Dfill")}
    mov = {s: [] for s in (1, 2, 3)}
    n_pair = n_na = 0
    for x in inf:
        i = pos.get(x["token"])
        if i is None:
            raise RuntimeError("교사 기하 없음 " + x["token"])
        ov = g["obj_valid"][i]
        if not ov.any() or len(x["gt_boxes"]) == 0:
            continue
        gxy = x["gt_boxes"][:, :2]; gn = x["gt_names"]
        fut = np.cumsum(x["gt_agent_fut_trajs"], 1); fm = x["gt_agent_fut_masks"]
        txy = g["obj_xy_cal"][i]; cls = g["obj_cls"][i]; ob = g["obj"][i]; vt = g["obj_vel_text"][i]
        used = set()
        cand = []
        D = np.linalg.norm(txy[:, None] - gxy[None], axis=-1)          # (8, G) 벡터화
        for k in np.where(ov)[0]:
            for j in np.where((gn == det[cls[k]]) & (D[k] < 2.0))[0]:
                cand.append((D[k, j], k, j))
        cand.sort()
        uk = set()
        for d, k, j in cand:
            if k in uk or j in used:
                continue
            uk.add(k); used.add(j)
            if not fm[j, :6].all():
                continue
            n_pair += 1
            moving = np.linalg.norm(fut[j, 5]) > 1.0
            for s in (1, 2, 3):
                gt = fut[j, 2 * s - 1]
                dd = ob[k, 7 + 2 * (s - 1): 9 + 2 * (s - 1)]
                cv = np.nan_to_num(vt[k]) * s
                if np.isfinite(dd).all():
                    errs["D"][s].append(np.linalg.norm(dd - gt))
                    errs["Dfill"][s].append(np.linalg.norm(dd - gt))
                else:
                    n_na += (s == 1)
                    errs["D"][s].append(np.nan)
                    errs["Dfill"][s].append(np.linalg.norm(cv - gt))
                errs["CV"][s].append(np.linalg.norm(cv - gt))
                errs["Z"][s].append(np.linalg.norm(gt))
                mov[s].append(moving)
    res = dict(n_pairs=n_pair, n_disp_na=n_na, note="train only; greedy same-class 2 m match; GT future fully observed to 3 s")
    for sub in ("all", "moving", "static"):
        r = {}
        for k in errs:
            v = []
            for s in (1, 2, 3):
                e = np.array(errs[k][s]); m = np.array(mov[s])
                sel = np.ones_like(m) if sub == "all" else (m if sub == "moving" else ~m)
                both = sel & np.isfinite(np.array(errs["D"][s]))   # D 유효 표본 공통 집합
                r[f"{k}_t{s}_common"] = float(np.nanmean(e[both]))
                r[f"{k}_t{s}_all"] = float(np.nanmean(e[sel])) if k != "D" else None
            r[f"{k}_ADE_common"] = float(np.mean([r[f"{k}_t{s}_common"] for s in (1, 2, 3)]))
        r["n"] = int(np.sum(mov[1])) if sub == "moving" else (int(np.sum(~np.array(mov[1]))) if sub == "static" else len(mov[1]))
        res[sub] = r
    json.dump(res, open(OUT, "w"), indent=1)
    print(json.dumps({s: {k: v for k, v in res[s].items() if "ADE" in k or k == "n"} for s in ("all", "moving", "static")}, indent=1), n_pair, n_na)


if __name__ == "__main__":
    main()
