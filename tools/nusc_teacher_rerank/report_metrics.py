# 신규(2026-12-02): 재선택 머리 판정 뒤 보고용 지표(CPU) — judge 가 고정한 선택(final_s*_*.npz)으로 1s/2s/3s 세분값만 다시 계산한다.
#   새 선택·조정 없음(val 튜닝 아님). 평가기 = tools/eval_nusc_planning.py(SparseDrive 새 평가기) 누적 평균, 미래 GT 완비 5,119 표본.
#   B 는 배포 평가 planning_nusc.json 과 같아야 한다(다르면 멈춤).
import json, os, sys
import numpy as np
W = "results/nusc_teacher_rerank_20261201"
DEP = "results/eval_prevfinal_m{}_ema_det_sel/planning_nusc.json"


def hz(v):
    c = [v[:j + 1].mean() for j in range(6)]
    return [float(c[1]), float(c[3]), float(c[5]), float((c[1] + c[3] + c[5]) / 3)]


out = {}
for s in range(3):
    z = np.load(os.path.join(W, f"prep_s{s}_val.npz")); ev = z["ev"]; L2, COL = z["L2"][ev], z["COL"][ev]; ar = np.arange(int(ev.sum()))
    sels = dict(B=z["sel_dep"][ev], cls_top1=z["cls"][ev].argmax(1), oracle16=L2.mean(-1).argmin(1))
    for arm in "GSO":
        f = np.load(os.path.join(W, f"final_s{s}_{arm}.npz")); assert (f["tokens"] == z["tokens"]).all()
        sels[arm] = (f["l2hat"] + float(f["mu"]) * f["pcol"]).argmin(1)[ev]
    r = {}
    for k, sel in sels.items():
        r[k] = dict(L2=hz(L2[ar, sel].mean(0)), col_pct=[100 * x for x in hz(COL[ar, sel].astype(np.float64).mean(0))], changed=float((sel != sels["B"]).mean()))
    d = json.load(open(DEP.format(s)))
    ref = [d["L2"][k] for k in ("1s", "2s", "3s", "avg")] + [100 * d["obj_box_col"][k] for k in ("1s", "2s", "3s", "avg")]
    got = r["B"]["L2"] + r["B"]["col_pct"]
    if np.abs(np.array(ref) - np.array(got)).max() > 1e-4:
        raise SystemExit(f"s{s} B 가 배포 평가와 다름 {ref} vs {got}")
    out[f"s{s}"] = r
summ = {}
for k in out["s0"]:
    A = np.array([out[f"s{s}"][k]["L2"] + out[f"s{s}"][k]["col_pct"] for s in range(3)])
    summ[k] = dict(mean=A.mean(0).tolist(), std=A.std(0, ddof=1).tolist(), cols=["L2_1s", "L2_2s", "L2_3s", "L2_avg", "col_1s", "col_2s", "col_3s", "col_avg"])
json.dump(dict(per_seed=out, summary=summ, n_eval=int(ev.sum()), note="B 는 배포 planning_nusc.json 과 1e-4 안에서 일치(검사함). 표준편차 ddof=1."),
          open(os.path.join(W, "report_metrics.json"), "w"), indent=1)
for k, v in summ.items():
    print(f"{k:9s} " + " ".join(f"{m:.4f}±{sd:.4f}" for m, sd in zip(v["mean"], v["std"])))
for s in range(3):
    print(s, {k: [round(x, 4) for x in out[f's{s}'][k]['L2'] + out[f's{s}'][k]['col_pct']] for k in "BGSO"})
