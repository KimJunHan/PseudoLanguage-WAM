# 수정(2026-12-03): 새 파일 — 장면 경계 초기화 재기준 보고(CPU, 새 선택·조정 없음). 구 규약(배포 기록) vs 새 규약(재기준 기록)을
#   시드별·3 시드 평균±표준편차(ddof=1)로 모은다.
#   인지: 평가 로그 마지막 지표 dict(mAP·NDS·지도 mAP_normal·AMOTA relink/raw). 계획: planning_nusc.json(학생 = splat 재채점 배포 선택),
#   교사 재선택 머리 G(final_s*_G.npz)와 선택 스택 v3(val_pick_s*.npz)의 선택은 prep_s*_val.npz 의 시점별 L2·충돌로
#   tools/nusc_teacher_rerank/report_metrics.py 와 같은 식(누적 평균 1/2/3 s, 미래 GT 완비 5,119 표본)으로 계산.
import ast
import glob
import json
import os
import sys

import numpy as np

SEEDS = (0,)   # 수정(2026-12-03 19:4x): 사용자 지시 "3시드 절대하지마라 한번만" — 시드 0 단일 실행 구 vs 새

REB = "results/rebaseline_scenereset_20261203"
OLD = dict(eval="results/eval_prevfinal_m{s}_ema_det_sel", rr="results/nusc_teacher_rerank_20261201", v3="results/selstack_20261203_v3")
NEW = dict(eval=REB + "/eval_m{s}_sel", eval_dep=REB + "/eval_m{s}_dep", rr=REB + "/rerank", v3=REB + "/selstack_v3")


def last_metrics(d):
    for f in sorted(glob.glob(os.path.join(os.path.realpath(os.path.join(d, "results.pkl")).rsplit("/", 1)[0], "eval_*.log")))[::-1]:
        txt = open(f, errors="ignore").read().replace("\r", "\n")
        ls = [l for l in txt.split("\n") if l.startswith("{'mAP'")]
        if ls:
            m = ast.literal_eval(ls[-1])
            return dict(mAP=m["mAP"], NDS=m["NDS"], map_mAP=m["mAP_normal"], AMOTA=m.get("tracking/amota"), AMOTA_raw=m.get("tracking_raw/amota"))
    return None


def hz(v):
    c = [v[:j + 1].mean() for j in range(6)]
    return [float(c[1]), float(c[3]), float(c[5]), float((c[1] + c[3] + c[5]) / 3)]


def plan_from_sel(rr, s, sel_full):
    z = np.load(os.path.join(rr, f"prep_s{s}_val.npz")); ev = z["ev"]
    L2, COL = z["L2"][ev], z["COL"][ev]; sel = sel_full[ev]; ar = np.arange(len(sel))
    return dict(L2=hz(L2[ar, sel].mean(0)), col=[100 * x for x in hz(COL[ar, sel].astype(np.float64).mean(0))])


def head_sel(rr, s):
    f = np.load(os.path.join(rr, f"final_s{s}_G.npz"))
    return (f["l2hat"] + float(f["mu"]) * f["pcol"]).argmin(1), f["tokens"]


def v3_sel(v3, rr, s):
    vp = np.load(os.path.join(v3, f"val_pick_s{s}.npz"))
    z = np.load(os.path.join(rr, f"prep_s{s}_val.npz"))
    pi = {t: i for i, t in enumerate(vp["tokens"].astype(str))}
    ix = np.array([pi[t] for t in z["tokens"].astype(str)])
    return vp["pick"][ix]


def student_plan(d):
    j = json.load(open(os.path.join(d, "planning_nusc.json")))
    return dict(L2=[j["L2"][k] for k in ("1s", "2s", "3s", "avg")], col=[100 * j["obj_box_col"][k] for k in ("1s", "2s", "3s", "avg")])


def collect(P, tag):
    out = {}
    for s in SEEDS:
        r = {}
        ed = P["eval"].format(s=s)
        r["percep"] = last_metrics(ed) if os.path.exists(os.path.join(ed, "results.pkl")) else None
        if r["percep"] is None and "eval_dep" in P:
            r["percep"] = last_metrics(P["eval_dep"].format(s=s))
        r["student"] = student_plan(ed) if os.path.exists(os.path.join(ed, "planning_nusc.json")) else None
        if "eval_dep" in P and os.path.exists(os.path.join(P["eval_dep"].format(s=s), "planning_nusc.json")):
            r["student_depsel"] = student_plan(P["eval_dep"].format(s=s))
        if os.path.exists(os.path.join(P["rr"], f"final_s{s}_G.npz")):
            r["head_G"] = plan_from_sel(P["rr"], s, head_sel(P["rr"], s)[0])
        if os.path.exists(os.path.join(P["v3"], f"val_pick_s{s}.npz")):
            r["stack_v3"] = plan_from_sel(P["rr"], s, v3_sel(P["v3"], P["rr"], s))
        out[f"s{s}"] = r
    return out


def agg(per, path):
    vals = []
    for s in SEEDS:
        v = per[f"s{s}"]
        for k in path:
            v = v.get(k) if isinstance(v, dict) else None
            if v is None:
                break
        vals.append(v)
    if any(v is None for v in vals):
        return None
    a = np.array(vals, np.float64)
    return dict(mean=a.mean(0).tolist(), std=(a.std(0, ddof=1) if len(a) > 1 else np.zeros_like(a[0])).tolist(), per_seed=a.tolist())


def main():
    res = dict(old=collect(OLD, "old"), new=collect(NEW, "new"))
    summ = {}
    for prot in ("old", "new"):
        S = {}
        for k in ("mAP", "NDS", "map_mAP", "AMOTA", "AMOTA_raw"):
            S[k] = agg(res[prot], ("percep", k))
        for arm in ("student", "student_depsel", "head_G", "stack_v3"):
            S[arm + "_L2"] = agg(res[prot], (arm, "L2"))
            S[arm + "_col"] = agg(res[prot], (arm, "col"))
        summ[prot] = S
    res["summary"] = summ
    os.makedirs(REB, exist_ok=True)
    json.dump(res, open(os.path.join(REB, "report_nusc.json"), "w"), indent=1)
    f = lambda x, i=None, d=4: "–" if x is None else (f"{x['mean'][i]:.{d}f}" if i is not None else f"{x['mean']:.{d}f}")
    print("| 지표 | 구 규약 | 새 규약 |\n|---|---|---|")
    for k in ("mAP", "NDS", "map_mAP", "AMOTA", "AMOTA_raw"):
        print(f"| {k} | {f(summ['old'][k])} | {f(summ['new'][k])} |")
    for arm in ("student", "student_depsel", "head_G", "stack_v3"):
        for m in ("L2", "col"):
            for i, h in enumerate(("1s", "2s", "3s", "avg")):
                print(f"| {arm} {m} {h} | {f(summ['old'][arm + '_' + m], i)} | {f(summ['new'][arm + '_' + m], i)} |")


if __name__ == "__main__":
    sys.exit(main())
