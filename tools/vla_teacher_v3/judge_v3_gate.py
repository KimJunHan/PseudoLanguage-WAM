# 수정(2026-12-01): 교사 재생성 v3 — 사전 등록 관문 판정(CPU). 규칙 = docs/teacher_regen_v3_20261201.md §5(고정 후 무수정).
"""입력: E(results/teacher_geom_accuracy_20261201/sets.json 의 E 2,000 표본 — train.B, 교사 A 미학습, val 미사용),
       v2 교사 A 탐욕 답(data/nuscenes/laq_cache/_index, 이미 있음), v3 교사 A 생성 문장(_gate_main_real, _gate_far_{real,lowres,shuffle}).
교사 물체 묶음(arm):
  v2        : v2 8 칸
  v3_main8  : v3 Q1 앞 8 칸(Objects 줄)       — 칸 수 귀속(A3) 의 기준
  v3_main   : v3 Q1 16 칸(Objects + More)
  v3_union  : v3_main ∪ v3 Q2(Far) — 같은 클래스 2 m 안 중복은 Q1 쪽만 남김   ← 판정 대상
  far_real / far_lowres / far_shuffle : Q2 만(귀속 A1·A2)
지표(tga_common.evaluate 와 같은 짝 규칙: 클래스별 탐욕 1:1, 2 m): 후보 GT 전체 재현율(거리 구간별), 2 m 정밀도, 같은 물체 |Δr|·AVE 짝 차.
--oracle: v3 묶음을 v3 정답(GT)으로 채워 판정 도구 자체를 점검(관문 판정 아님).
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "tools/vla_teacher"))
sys.path.insert(0, os.path.join(ROOT, "tools/teacher_geom_accuracy"))
import common_v3 as C3  # noqa: E402
import tga_common as TG  # noqa: E402

BINS = ((0, 10), (10, 20), (20, 30), (30, 57))
PREREG = dict(far20_30_min=0.10, far30_57_min=0.05, near_noninf=-0.02, prec_noninf=-0.05, far_prec_min=0.25,
              dr_ub=0.10, ave_ub=0.10)


def objs_v2style(parsed):
    return TG.v2_objects(parsed)


def dedup_union(main, far, gate=2.0):
    out = list(main)
    for o in far:
        if not any(m["cls"] == o["cls"] and np.hypot(m["x"] - o["x"], m["y"] - o["y"]) <= gate for m in main):
            out.append(o)
    return out


def load_gate(root, name, tokens, parse):
    p = os.path.join(root, name, "teacher_A.jsonl")
    d = {}
    for line in open(p):
        e = json.loads(line)
        if e["token"] in tokens:
            if not e.get("grammar_ok", False):
                raise SystemExit(f"{name} {e['token']}: grammar_ok=False (G0 위반 — 판정 중단)")
            d[e["token"]] = parse(e["gen_text"])
    miss = set(tokens) - set(d)
    if miss:
        raise SystemExit(f"{name}: E 표본 {len(miss)} 개 답 없음")
    return d


def recall_rows(rg):
    import pandas as pd
    g = pd.DataFrame(rg)
    g["bin"] = None
    for lo, hi in BINS:
        g.loc[(g.rG >= lo) & (g.rG < hi), "bin"] = f"{lo}-{hi}"
    return g


def paired_recall(ga, gb, bin_, n=1000, seed=20261201):
    """같은 GT 행(token, gidx) 의 2 m 재현율 차(b − a), 장면 붓스트랩."""
    A = ga[ga.bin == bin_] if bin_ else ga
    B = gb[gb.bin == bin_] if bin_ else gb
    M = A.merge(B, on=["token", "gidx"], suffixes=("_a", "_b"))
    sc = M.scene_a.values
    us, inv = np.unique(sc, return_inverse=True)
    da = np.bincount(inv, weights=M.ok2_a.astype(float), minlength=len(us))
    db = np.bincount(inv, weights=M.ok2_b.astype(float), minlength=len(us))
    nn = np.bincount(inv, minlength=len(us)).astype(float)
    rng = np.random.default_rng(seed); idx = rng.integers(0, len(us), size=(n, len(us)))
    bs = (db[idx].sum(1) - da[idx].sum(1)) / nn[idx].sum(1)
    return dict(n=int(len(M)), a=float(M.ok2_a.mean()), b=float(M.ok2_b.mean()), delta=float(M.ok2_b.mean() - M.ok2_a.mean()),
                ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])


def paired_prec(ta, tb, n=1000, seed=20261201):
    import pandas as pd
    A = pd.DataFrame(ta).groupby("scene").m2.agg(["sum", "count"]); B = pd.DataFrame(tb).groupby("scene").m2.agg(["sum", "count"])
    sc = A.index.union(B.index); A = A.reindex(sc, fill_value=0); B = B.reindex(sc, fill_value=0)
    rng = np.random.default_rng(seed); idx = rng.integers(0, len(sc), size=(n, len(sc)))
    pa = A["sum"].values[idx].sum(1) / np.maximum(A["count"].values[idx].sum(1), 1)
    pb = B["sum"].values[idx].sum(1) / np.maximum(B["count"].values[idx].sum(1), 1)
    a = A["sum"].sum() / max(A["count"].sum(), 1); b = B["sum"].sum() / max(B["count"].sum(), 1)
    return dict(a=float(a), b=float(b), delta=float(b - a), ci=[float(np.percentile(pb - pa, 2.5)), float(np.percentile(pb - pa, 97.5))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate_root", default="/home1/irteam/data-vol1/src/HiP-AD/data/nuscenes/laq_cache_v3_gate")
    ap.add_argument("--data_dir", default=os.path.join(ROOT, "data/vla_teacher/v3"))
    ap.add_argument("--oracle", action="store_true")
    ap.add_argument("--out", default=os.path.join(ROOT, "results/teacher_regen_v3_20261201/gate_v3.json"))
    a = ap.parse_args()
    st = json.load(open(os.path.join(a.data_dir, "stats_train.json")))
    K, M = st["k_total"], st["m_far"]
    sets = TG.load_sets(); E = sets["E"] if "E" in sets else sets["sets"]["E"]
    E = list(E)
    tokE = set(E)
    infos = TG.load_infos(); by = {i["token"]: i for i in infos} if isinstance(infos, list) else infos
    conds = TG.scene_conditions()
    lab8 = TG.label8(E)
    v2 = TG.load_current_teacher_train(E)
    pm = lambda t: C3.parse_main(t, K)[0]  # noqa: E731
    pf = lambda t: C3.parse_far(t, M)[0]  # noqa: E731
    if a.oracle:
        main, far = {}, {}
        for fn, dst, prs in (("teacher_gt_train.jsonl", main, pm), ("teacher_far_train.jsonl", far, pf)):
            for line in open(os.path.join(a.data_dir, fn)):
                k = line.find('"token": "'); t = line[k + 10:k + 42]
                if t in tokE:
                    dst[t] = prs(json.loads(line)["answer"])
        far_var = dict(real=far, lowres=far, shuffle={E[(i + len(E) // 2) % len(E)]: far[t] for i, t in enumerate(E)})
    else:
        main = load_gate(a.gate_root, "_gate_main_real", tokE, pm)
        far_var = {v: load_gate(a.gate_root, f"_gate_far_{v}", tokE, pf) for v in ("real", "lowres", "shuffle")}
    arms = dict(v2=v2,
                v3_main8={t: objs_v2style(main[t]["v2"]["objects"]) for t in E},
                v3_main={t: objs_v2style(main[t]["v2"]["objects"] + main[t]["more"]) for t in E})
    arms["v3_union"] = {t: dedup_union(arms["v3_main"][t], objs_v2style(far_var["real"][t])) for t in E}
    for v in ("real", "lowres", "shuffle"):
        arms[f"far_{v}"] = {t: objs_v2style(far_var[v][t]) for t in E}
    R = {}
    for k, d in arms.items():
        rt, rg = TG.evaluate(d, E, by, lab8, conds)
        R[k] = (rt, rg, recall_rows(rg))
    out = dict(prereg=PREREG, n_E=len(E), oracle=a.oracle, summary={k: TG.summarize(v[0], v[1])["all"] for k, v in R.items()})
    cmp = {}
    gv2, gu = R["v2"][2], R["v3_union"][2]
    for lo, hi in BINS:
        cmp[f"recall_{lo}-{hi}"] = paired_recall(gv2, gu, f"{lo}-{hi}")
    cmp["precision"] = paired_prec(R["v2"][0], R["v3_union"][0])
    cmp["far_precision"] = TG.ratio_ci([r["m2"] for r in R["far_real"][0]], [1] * len(R["far_real"][0]),
                                       [r["scene"] for r in R["far_real"][0]])
    cmp["dr_same_object"] = TG.paired_delta(R["v2"][1], R["v3_union"][1], key="dr")
    cmp["ave_moving_same_object"] = TG.paired_delta(R["v2"][1], R["v3_union"][1], key="ave", moving=True)
    cmp["A1_lowres_far20_57"] = {b: paired_recall(R["far_lowres"][2], R["far_real"][2], b) for b in ("20-30", "30-57")}
    cmp["A2_shuffle_far20_57"] = {b: paired_recall(R["far_real"][2], R["far_shuffle"][2], b) for b in ("20-30", "30-57")}
    cmp["A3_slots_all"] = paired_recall(R["v3_main8"][2], R["v3_main"][2], None)
    cmp["v3main8_vs_v2_all"] = paired_recall(gv2, R["v3_main8"][2], None)
    P = PREREG
    G = dict(
        G1_far=cmp["recall_20-30"]["delta"] >= P["far20_30_min"] and cmp["recall_20-30"]["ci"][0] > 0
        and cmp["recall_30-57"]["delta"] >= P["far30_57_min"] and cmp["recall_30-57"]["ci"][0] > 0,
        G2_near=cmp["recall_0-10"]["ci"][0] >= P["near_noninf"] and cmp["recall_10-20"]["ci"][0] >= P["near_noninf"],
        G3_prec=cmp["precision"]["ci"][0] >= P["prec_noninf"] and cmp["far_precision"][0] >= P["far_prec_min"],
        G4_dr=cmp["dr_same_object"].get("n", 0) > 0 and cmp["dr_same_object"]["ci"][1] <= P["dr_ub"],
        G5_ave=cmp["ave_moving_same_object"].get("n", 0) > 0 and cmp["ave_moving_same_object"]["ci"][1] <= P["ave_ub"],
        A2_teacher_link=all(cmp["A2_shuffle_far20_57"][b]["ci"][1] < 0 for b in ("20-30", "30-57")))
    G["PASS"] = all(G.values())
    G["A1_crop_resolution_claim"] = all(cmp["A1_lowres_far20_57"][b]["ci"][0] > 0 for b in ("20-30", "30-57"))
    G["A3_slot_claim"] = cmp["A3_slots_all"]["ci"][0] > 0
    out.update(compare=cmp, gates=G)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1, ensure_ascii=False, default=float)
    print(json.dumps(dict(gates=G, compare={k: (v if not isinstance(v, dict) or "delta" not in v else
                                                 dict(delta=round(v["delta"], 4), ci=[round(x, 4) for x in v["ci"]]))
                                             for k, v in cmp.items()}), indent=1, ensure_ascii=False, default=float)[:5000])


if __name__ == "__main__":
    main()
