# 수정(2026-12-02): 새 파일(CPU) — 사전 등록 판정(docs/teacher_spatial_improve_20261202.md §5). 집합 E(train.B 2,000), val 미사용.
"""입력 생성 jsonl(gen_wm_fast 형식) → eval_mf.load_gen(카메라별 파싱·복원·병합) → tga_common.evaluate(클래스별 탐욕 2 m 짝).
군: base = MF-PCG 1F SFT 파일럿, grpo, geo(real), geo_shuffle, v2 = 현 교사 탐욕 답(캐시 색인).
--oracle_as_arms: 모든 군 자리에 정답 문자열(oracle_gen_E)을 넣어 도구만 점검(판정 아님)."""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools/teacher_geom_accuracy"))
import tga_common as G  # noqa: E402
import eval_mf as EM  # noqa: E402

GA = "results/teacher_geom_accuracy_20261201"
DEF = dict(base=f"{GA}/pilot_1F/gen_eval_1F.jsonl",
           grpo="results/teacher_spatial_improve_20261202/arm_grpo/gen_eval_1F.jsonl",
           geo="results/teacher_spatial_improve_20261202/arm_geo/gen_eval_1F_real.jsonl",
           geo_shuffle="results/teacher_spatial_improve_20261202/arm_geo/gen_eval_1F_shuffle.jsonl")


def per_sample(rt, rg, by):
    import pandas as pd
    t = pd.DataFrame(rt); g = pd.DataFrame(rg)
    a1 = t.groupby("token").agg(prec_num=("m2", "sum"), prec_den=("m2", "size"))
    a2 = g[g.in8].groupby("token").agg(rec8_num=("ok2", "sum"), rec8_den=("ok2", "size"))
    a3 = g.groupby("token").agg(recall_num=("ok2", "sum"), recall_den=("ok2", "size"))
    d = a1.join(a2, how="outer").join(a3, how="outer").fillna(0)
    d["scene"] = [by[x]["scene_token"] for x in d.index]
    return d


def deltas(A, B):
    """B − A. A, B = (rt, rg, ps)."""
    return dict(d_prec2=G.paired_ratio_delta(A[2], B[2], "prec"), d_recall_all2=G.paired_ratio_delta(A[2], B[2], "recall"),
                d_rec8_2=G.paired_ratio_delta(A[2], B[2], "rec8"), d_dr_abs=G.paired_delta(A[1], B[1], key="dr"),
                d_ave_moving=G.paired_delta(A[1], B[1], key="ave", moving=True), d_ave=G.paired_delta(A[1], B[1], key="ave"))


def main():
    ap = argparse.ArgumentParser()
    for k, v in DEF.items():
        ap.add_argument(f"--{k}", default=v)
    ap.add_argument("--oracle_as_arms", action="store_true")
    ap.add_argument("--out", default=os.path.join(ROOT, "results/teacher_spatial_improve_20261202/judge_tsi.json"))
    a = ap.parse_args()
    sets = G.load_sets(); infos = G.load_infos(); by = {i["token"]: i for i in infos}; chain = G.prev_chain(infos)
    toks = sets["E"]; ts = set(toks); conds = G.scene_conditions(); lab8 = G.label8(toks); ctx = (by, lab8, conds)
    v2 = G.load_current_teacher_train(toks)
    rt, rg = G.evaluate(v2, toks, *ctx); R = {"v2": (rt, rg, per_sample(rt, rg, by))}
    res = dict(arms={}, summary={"v2": G.summarize(rt, rg)})
    # 수정(12-02 18:5x, 조정자 요청 — 보고만, 판정 규칙 불변): 짝 BEV 유클리드 위치 오차·속도 오차(≤0.5 m·≤0.5 m/s 비율 포함)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import judge_prec as JP
    PR = {"v2": JP.pos_rows(v2, toks, by)}; res["pos_vel_report"] = {"v2": JP.report(PR["v2"])}
    paths = {k: getattr(a, k) for k in DEF}
    if a.oracle_as_arms:
        paths = {k: os.path.join(ROOT, GA, "mf_data/oracle_gen_E.jsonl") for k in DEF}
    for k, p in paths.items():
        p = p if os.path.isabs(p) else os.path.join(ROOT, p)
        if not os.path.exists(p):
            res["arms"][k] = "missing"; continue
        te, st = EM.load_gen(p, ts, chain)
        rt, rg = G.evaluate(te["direct"], toks, *ctx)
        R[k] = (rt, rg, per_sample(rt, rg, by)); res["summary"][k] = G.summarize(rt, rg)
        PR[k] = JP.pos_rows(te["direct"], toks, by); res["pos_vel_report"][k] = JP.report(PR[k])
        res["arms"][k] = dict(format=st, hit_max_rate=st["hit_max"] / st["rows"], bad_line_rate=st["bad_lines"] / max(st["lines"], 1))
        print(k, json.dumps(st), flush=True)
    V = {}
    for x in ("grpo", "geo"):
        if x not in R or "base" not in R:
            continue
        d = deltas(R["base"], R[x]); fm = res["arms"][x]
        F0 = fm["hit_max_rate"] <= 0.01 and fm["bad_line_rate"] <= 0.05
        up_r = d["d_recall_all2"]["ci"][0] > 0; up_p = d["d_prec2"]["ci"][0] > 0
        F1 = (up_r or up_p) and d["d_recall_all2"]["ci"][0] >= -0.02 and d["d_prec2"]["ci"][0] >= -0.02
        F2 = d["d_dr_abs"].get("n", 0) > 0 and d["d_dr_abs"]["ci"][1] <= 0.05
        F3 = d["d_ave_moving"].get("n", 0) > 0 and d["d_ave_moving"]["ci"][1] <= 0.10
        v = dict(deltas_vs_base=d, F0_format=F0, F1_detect=F1, F1_recall_up=up_r, F1_prec_up=up_p, F2_range=F2, F3_speed_noninf=F3)
        ok = F0 and F1 and F2 and F3
        if x == "geo":
            if "geo_shuffle" in R:
                ds = deltas(R["geo"], R["geo_shuffle"])   # 섞음 − 진짜
                A_r = (not up_r) or ds["d_recall_all2"]["ci"][1] < 0
                A_p = (not up_p) or ds["d_prec2"]["ci"][1] < 0
                v.update(shuffle_minus_real=ds, A2_geo_used=bool(A_r and A_p))
                ok = ok and A_r and A_p
            else:
                v["A2_geo_used"] = None; ok = False
        v["PASS"] = bool(ok); V[x] = v
    # 교사 정확도 관문 TG(현 v2 교사 대비): 각 군 독립 보고
    TG = {}
    for x in ("base", "grpo", "geo"):
        if x not in R:
            continue
        d = deltas(R["v2"], R[x])
        TG[x] = dict(deltas_vs_v2=d,
                     T1_recall=d["d_recall_all2"]["delta"] >= 0.10 and d["d_recall_all2"]["ci"][0] > 0,
                     T2_prec=d["d_prec2"]["delta"] >= 0.05 and d["d_prec2"]["ci"][0] > 0,
                     T3_range=d["d_dr_abs"].get("n", 0) > 0 and d["d_dr_abs"]["ci"][1] <= 0.0,
                     T4_speed=d["d_ave_moving"].get("n", 0) > 0 and d["d_ave_moving"]["ci"][1] <= 0.10)
        TG[x]["PASS"] = bool(TG[x]["T1_recall"] and TG[x]["T2_prec"] and TG[x]["T3_range"] and TG[x]["T4_speed"])
    res["arm_verdict"] = V; res["teacher_gate_vs_v2"] = TG
    res["pos_vel_paired_vs_base"] = {x: dict(pos=JP.paired(PR["base"], PR[x], "pos"), vel_moving=JP.paired(PR["base"], PR[x], "vel", moving=True))
                                     for x in ("grpo", "geo") if x in PR and "base" in PR}
    res["not_covered_by_format"] = ["heading", "3s displacement ADE", "map"]
    if a.oracle_as_arms:
        res["NOTE"] = "oracle tool check — not a verdict"
        a.out = a.out.replace(".json", "_oracle_check.json")
    json.dump(res, open(a.out, "w"), indent=1, default=float)
    print(json.dumps({k: v["PASS"] for k, v in V.items()}), json.dumps({k: v["PASS"] for k, v in TG.items()}))


if __name__ == "__main__":
    main()
