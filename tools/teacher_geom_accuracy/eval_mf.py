# 수정(2026-12-01): 사용자 지시 "2 단계 파일럿 판정(1F vs 4F + 섞은 프레임)" — 새 파일(CPU). 규칙 = docs/teacher_geom_accuracy_20261201.md §4.2(사전 등록).
"""생성 jsonl(gen_wm_fast 형식: token, cam, gen_text, hit_max) → 카메라별 파싱·보정 복원(lift) → 카메라 겹침 병합 → 표본 물체 목록.
속도 추정 두 가지(v_direct = 답의 v, v_geo = 궤적 최소제곱)를 따로 채점한다. 비교 기준 = 현 교사 탐욕 답(캐시 색인, 같은 E).
사용:
  python eval_mf.py --arm4 <gen 4F> --arm1 <gen 1F> --shuf <gen 4F 섞음> [--tag pilot]   → mf_judge_<tag>.json
  python eval_mf.py --oracle   → 정답 문자열을 생성으로 넣은 채점(도구 점검, 판정 아님)"""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tga_common as G  # noqa: E402
import mf_format as M  # noqa: E402


def load_gen(path, toks, chain):
    rows = defaultdict(dict); stat = dict(rows=0, hit_max=0, bad_lines=0, lines=0, count_mismatch=0, no_count=0)
    for line in open(path):
        r = json.loads(line)
        if r["token"] not in toks:
            continue
        rows[r["token"]][r["cam"]] = r
    out = {"direct": {}, "geo": {}}
    for t in toks:
        if len(rows.get(t, {})) != 6:
            raise RuntimeError(f"{path}: {t} 캠 행 {len(rows.get(t, {}))}/6")
        per = []
        for cam in M.CAMS:
            r = rows[t][cam]; stat["rows"] += 1; stat["hit_max"] += bool(r.get("hit_max"))
            objs, bad, nd = M.parse_answer(r["gen_text"])
            stat["bad_lines"] += bad; stat["lines"] += len(objs) + bad
            stat["no_count"] += nd is None; stat["count_mismatch"] += (nd is not None and nd != len(objs) + bad)
            per.append(M.lift_objects(objs, chain[t], cam))
        out["direct"][t] = M.merge(per, "v_direct"); out["geo"][t] = M.merge(per, "v_geo")
    return out, stat


def oracle_rows(toks, chain, path):
    with open(path, "w") as f:
        for t in toks:
            for cam in M.CAMS:
                f.write(json.dumps(dict(token=t, cam=cam, gen_text=M.format_answer(M.gt_objects(chain[t], cam)), hit_max=False)) + "\n")


def per_sample(rt, rg, by):
    import pandas as pd
    t = pd.DataFrame(rt); g = pd.DataFrame(rg)
    a1 = t.groupby("token").agg(prec_num=("m2", "sum"), prec_den=("m2", "size"))
    g8 = g[g.in8]
    a2 = g8.groupby("token").agg(rec_num=("ok2", "sum"), rec_den=("ok2", "size"))
    d = a1.join(a2, how="outer").fillna(0)
    d["scene"] = [by[x]["scene_token"] for x in d.index]
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm4"); ap.add_argument("--arm1"); ap.add_argument("--shuf")
    ap.add_argument("--tag", default="pilot")
    ap.add_argument("--oracle", action="store_true")
    a = ap.parse_args()
    sets = G.load_sets(); infos = G.load_infos(); by = {i["token"]: i for i in infos}; chain = G.prev_chain(infos)
    toks = sets["E"]; conds = G.scene_conditions(); lab8 = G.label8(toks); ctx = (by, lab8, conds)
    ts = set(toks)
    greedy = G.load_current_teacher_train(toks)
    g_rt, g_rg = G.evaluate(greedy, toks, *ctx); g_sum = G.summarize(g_rt, g_rg); g_ps = per_sample(g_rt, g_rg, by)
    if a.oracle:
        p = os.path.join(G.OUT, "mf_data/oracle_gen_E.jsonl"); oracle_rows(toks, chain, p)
        arms = {"oracle": p}
    else:
        arms = {"4F": a.arm4, "1F": a.arm1, "4F_shuf": a.shuf}
    res = dict(greedy=g_sum, arms={})
    R = {}
    for name, path in arms.items():
        if not path:
            continue
        te, st = load_gen(path, ts, chain)
        res["arms"][name] = dict(format=st)
        for vk in ("direct", "geo"):
            rt, rg = G.evaluate(te[vk], toks, *ctx)
            R[(name, vk)] = (rt, rg)
            s = G.summarize(rt, rg)
            ps = per_sample(rt, rg, by)
            res["arms"][name][vk] = dict(summary=s,
                                         vs_greedy=dict(d_prec2=G.paired_ratio_delta(g_ps, ps, "prec"), d_rec8_2=G.paired_ratio_delta(g_ps, ps, "rec"),
                                                        d_dr_abs=G.paired_delta(g_rg, rg, key="dr"),
                                                        d_ave=G.paired_delta(g_rg, rg, key="ave"),
                                                        d_ave_moving=G.paired_delta(g_rg, rg, key="ave", moving=True)))
        print(name, json.dumps(st), flush=True)
    if not a.oracle and ("4F", "direct") in R:
        # 판정(§4.2). 속도 추정 2 개 → 각각 97.5 % 구간(Bonferroni α/2)으로 다시 잼.
        def ci975(rga, rgb, moving):
            d = G.paired_delta(rga, rgb, key="ave", moving=moving, n=2000)
            return d
        v4 = res["arms"]["4F"]
        geo_ok = {}
        for vk in ("direct", "geo"):
            vs = v4[vk]["vs_greedy"]
            fmt = res["arms"]["4F"]["format"]
            P0 = fmt["hit_max"] / fmt["rows"] <= 0.01 and fmt["bad_lines"] / max(fmt["lines"], 1) <= 0.05
            P1 = vs["d_prec2"]["delta"] >= 0.05 and vs["d_prec2"]["ci"][0] > 0
            P2 = vs["d_rec8_2"]["ci"][0] >= -0.02
            P3 = vs["d_dr_abs"]["ci"][1] <= 0.05
            # 속도: 같은 GT 물체(두 교사 모두 2 m 짝) 위 AVE, 상대 −30 % 이상 ∧ 97.5 % 상한 < 0
            from tga_common import T as TG
            def vrule(d):
                return d.get("n", 0) > 0 and d["rel"] <= -0.30 and d["ci975"][1] < 0
            for key, mv in (("d_ave", None), ("d_ave_moving", True)):
                d = vs[key]
                if d.get("n", 0):
                    import pandas as pd  # noqa: F401
                    rr = G.paired_delta(g_rg, R[("4F", vk)][1], key="ave", moving=mv, n=2000)
                    # 97.5 % 구간: 같은 붓스트랩을 백분위 1.25/98.75 로 다시 계산
                    d["ci975"] = _ci(g_rg, R[("4F", vk)][1], mv, 0.0125)
            V1 = vrule(vs["d_ave"]); V2 = vrule(vs["d_ave_moving"])
            # 귀속: 4F vs 1F(같은 추정기), 섞은 프레임 vs 4F — 이동 물체 AVE
            A1 = _ci(R[("1F", vk)][1], R[("4F", vk)][1], True, 0.0125) if ("1F", vk) in R else None
            A2 = _ci(R[("4F", vk)][1], R[("4F_shuf", vk)][1], True, 0.0125) if ("4F_shuf", vk) in R else None
            geo_ok[vk] = dict(P0_format=P0, P1_prec=P1, P2_recall=P2, P3_range=P3, V1_ave=V1, V2_ave_moving=V2,
                              A1_4F_better_than_1F=None if A1 is None else A1[1] < 0, A2_shuffle_hurts=None if A2 is None else A2[0] > 0,
                              A1_ci975=A1, A2_ci975=A2)
        geom = geo_ok["direct"]["P0_format"] and geo_ok["direct"]["P1_prec"] and geo_ok["direct"]["P2_recall"] and geo_ok["direct"]["P3_range"]
        vel = {vk: g["V1_ave"] and g["V2_ave_moving"] for vk, g in geo_ok.items()}
        attr = {vk: bool(g["A1_4F_better_than_1F"]) and bool(g["A2_shuffle_hurts"]) for vk, g in geo_ok.items()}
        res["verdict"] = dict(per_estimator=geo_ok, GEOMETRY_PASS=bool(geom), VELOCITY_PASS=any(vel.values()),
                              velocity_estimators_passing=[k for k, v in vel.items() if v],
                              MULTIFRAME_ATTRIBUTION=any(attr[k] and vel[k] for k in vel), PASS=bool(geom and any(vel.values())))
        print(json.dumps(res["verdict"], default=str))
    name = "mf_oracle.json" if a.oracle else f"mf_judge_{a.tag}.json"
    json.dump(res, open(os.path.join(G.OUT, name), "w"), indent=1, default=float)
    if a.oracle:
        s = res["arms"]["oracle"]
        print(json.dumps({vk: dict(prec2=s[vk]["summary"]["all"]["prec2"][0], rec8_2=s[vk]["summary"]["all"]["rec8_2"][0],
                                   ave=s[vk]["summary"]["all"].get("ave"), ave_moving=s[vk]["summary"]["all"].get("ave_moving"),
                                   dr=s[vk]["summary"]["all"]["dr_abs_2m"][0]) for vk in ("direct", "geo")}, default=float))


def _ci(rga, rgb, moving, q):
    """같은 GT 물체에서 AVE 차(b − a)의 장면 붓스트랩 [q, 1−q] 구간."""
    import pandas as pd
    A = pd.DataFrame(rga); B = pd.DataFrame(rgb)
    A = A[A.ok2]; B = B[B.ok2]
    Mg = A.merge(B, on=["token", "gidx"], suffixes=("_a", "_b"))
    Mg = Mg[np.isfinite(Mg.vgx_a) & np.isfinite(Mg.tvx_a) & np.isfinite(Mg.tvx_b)]
    if moving:
        Mg = Mg[np.hypot(Mg.vgx_a, Mg.vgy_a) >= G.MOVE_TH]
    if len(Mg) == 0:
        return [float("nan"), float("nan")]
    d = np.hypot(Mg.tvx_b - Mg.vgx_a, Mg.tvy_b - Mg.vgy_a).values - np.hypot(Mg.tvx_a - Mg.vgx_a, Mg.tvy_a - Mg.vgy_a).values
    sc = Mg.scene_a.values
    us, inv = np.unique(sc, return_inverse=True)
    s = np.bincount(inv, weights=d, minlength=len(us)); c = np.bincount(inv, minlength=len(us))
    rng = np.random.default_rng(20261201); idx = rng.integers(0, len(us), size=(2000, len(us)))
    bs = s[idx].sum(1) / np.maximum(c[idx].sum(1), 1)
    return [float(np.percentile(bs, 100 * q)), float(np.percentile(bs, 100 * (1 - q)))]


if __name__ == "__main__":
    main()
