# 수정(2026-12-02): 새 파일(CPU) — 군 grpo_prec 판정(docs/teacher_spatial_improve_20261202.md §9, 별도 사전 등록) + 짝 위치·속도 오차 보고.
"""집합 E1000 = sets.json E 를 sha1('tga20261201'+token) 순으로 앞 1,000 표본(train.B). val 미사용.
군: base4 = MF-PCG 4F SFT 파일럿(gen_eval_4F.jsonl 의 E1000 행), prec = grpo_prec, v2 = 현 교사.
짝 위치 오차 = 같은 클래스 2 m 탐욕 짝(tga_common.match_sample)의 BEV 유클리드 거리. 속도 = v_direct(답의 v) 와 v_geo(궤적) 각각.
--oracle_as_arms: 정답 문자열로 도구 점검."""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools/teacher_geom_accuracy"))
import tga_common as G  # noqa: E402
import eval_mf as EM  # noqa: E402
import judge_tsi as JT  # noqa: E402  (per_sample·deltas)

GA = "results/teacher_geom_accuracy_20261201"


def e1000():
    return sorted(G.load_sets()["E"], key=G.sha1)[:1000]


def pos_rows(teacher, toks, by):
    out = []
    for t in toks:
        info = by[t]; objs = teacher[t]
        _, p2 = G.match_sample(info, objs, G.GATE)
        gb = np.asarray(info["gt_boxes"]); gv = np.asarray(info["gt_velocity"], float)
        for i, j in p2.items():
            o = objs[i]; v = o.get("v")
            ve = np.nan if (v is None or not np.isfinite(gv[j]).all()) else float(np.hypot(v[0] - gv[j, 0], v[1] - gv[j, 1]))
            out.append(dict(token=t, gidx=int(j), scene=info["scene_token"], pos=float(np.hypot(o["x"] - gb[j, 0], o["y"] - gb[j, 1])),
                            vel=ve, moving=bool(np.isfinite(gv[j]).all() and np.hypot(*gv[j]) >= G.MOVE_TH)))
    return out


def report(rows):
    import pandas as pd
    d = pd.DataFrame(rows)
    if not len(d):
        return dict(n=0)
    v = d[np.isfinite(d.vel)]; vm = v[v.moving]
    return dict(n=int(len(d)), pos_mean=float(d.pos.mean()), pos_le_0p5=float((d.pos <= 0.5).mean()),
                vel_mean=float(v.vel.mean()) if len(v) else None, vel_moving_mean=float(vm.vel.mean()) if len(vm) else None,
                vel_le_0p5=float((v.vel <= 0.5).mean()) if len(v) else None, vel_moving_le_0p5=float((vm.vel <= 0.5).mean()) if len(vm) else None)


def paired(ra, rb, col, moving=None, n=1000, seed=20261201):
    import pandas as pd
    A = pd.DataFrame(ra); B = pd.DataFrame(rb)
    Mg = A.merge(B, on=["token", "gidx"], suffixes=("_a", "_b"))
    Mg = Mg[np.isfinite(Mg[col + "_a"]) & np.isfinite(Mg[col + "_b"])]
    if moving is not None:
        Mg = Mg[Mg.moving_a == moving]
    if not len(Mg):
        return dict(n=0)
    dd = (Mg[col + "_b"] - Mg[col + "_a"]).values
    m, lo, hi, nn = G.T.bootstrap_ci(dd, Mg.scene_a.values, n=n, seed=seed)
    return dict(n=int(nn), mean_a=float(Mg[col + "_a"].mean()), mean_b=float(Mg[col + "_b"].mean()), delta=m, ci=[lo, hi],
                rel=float(Mg[col + "_b"].mean() / Mg[col + "_a"].mean() - 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base4", default=f"{GA}/pilot_4F/gen_eval_4F.jsonl")
    ap.add_argument("--prec", default="results/teacher_spatial_improve_20261202/arm_grpo_prec/gen_eval_4F_E1000.jsonl")
    ap.add_argument("--oracle_as_arms", action="store_true")
    ap.add_argument("--out", default=os.path.join(ROOT, "results/teacher_spatial_improve_20261202/judge_prec.json"))
    a = ap.parse_args()
    infos = G.load_infos(); by = {i["token"]: i for i in infos}; chain = G.prev_chain(infos)
    toks = e1000(); ts = set(toks); conds = G.scene_conditions(); lab8 = G.label8(toks); ctx = (by, lab8, conds)
    v2 = G.load_current_teacher_train(toks)
    rt, rg = G.evaluate(v2, toks, *ctx)
    R = {"v2": (rt, rg, JT.per_sample(rt, rg, by))}; P = {"v2": pos_rows(v2, toks, by)}
    res = dict(set="E1000", report={"v2": report(P["v2"])}, arms={})
    paths = dict(base4=a.base4, prec=a.prec)
    if a.oracle_as_arms:
        paths = {k: os.path.join(GA, "mf_data/oracle_gen_E.jsonl") for k in paths}
    for k, p in paths.items():
        p = p if os.path.isabs(p) else os.path.join(ROOT, p)
        if not os.path.exists(p):
            res["arms"][k] = "missing"; continue
        te, st = EM.load_gen(p, ts, chain)
        res["arms"][k] = dict(format=st, hit_max_rate=st["hit_max"] / st["rows"], bad_line_rate=st["bad_lines"] / max(st["lines"], 1))
        for vk in ("direct", "geo"):
            rt, rg = G.evaluate(te[vk], toks, *ctx)
            R[(k, vk)] = (rt, rg, JT.per_sample(rt, rg, by)); P[(k, vk)] = pos_rows(te[vk], toks, by)
            res["report"][f"{k}_{vk}"] = report(P[(k, vk)])
    if ("prec", "direct") in R and ("base4", "direct") in R:
        b, x = R[("base4", "direct")], R[("prec", "direct")]
        d = JT.deltas(b, x); fm = res["arms"]["prec"]
        pp = paired(P[("base4", "direct")], P[("prec", "direct")], "pos")
        vv = paired(P[("base4", "direct")], P[("prec", "direct")], "vel", moving=True)
        F0 = fm["hit_max_rate"] <= 0.01 and fm["bad_line_rate"] <= 0.05
        P1 = pp.get("n", 0) > 0 and pp["delta"] <= -0.10 and pp["ci"][1] < 0
        V1 = vv.get("n", 0) > 0 and vv["ci"][1] < 0 and vv["rel"] <= -0.15
        N1 = d["d_recall_all2"]["ci"][0] >= -0.03 and d["d_prec2"]["ci"][0] >= -0.03
        res["verdict"] = dict(paired_pos=pp, paired_vel_moving=vv, deltas=d, F0_format=F0, P1_pos=P1, V1_vel=V1, N1_detect=N1,
                              PASS=bool(F0 and P1 and V1 and N1),
                              paired_vel_moving_vgeo=paired(P[("base4", "geo")], P[("prec", "geo")], "vel", moving=True))
        res["vs_v2"] = dict(pos=paired(P["v2"], P[("prec", "direct")], "pos"), vel_moving=paired(P["v2"], P[("prec", "direct")], "vel", moving=True),
                            deltas=JT.deltas(R["v2"], x))
    if a.oracle_as_arms:
        res["NOTE"] = "oracle tool check — not a verdict"; a.out = a.out.replace(".json", "_oracle_check.json")
    json.dump(res, open(a.out, "w"), indent=1, default=float)
    print(json.dumps(res["report"], default=float)[:1500]); print(json.dumps(res.get("verdict", {}).get("PASS")))


if __name__ == "__main__":
    main()
