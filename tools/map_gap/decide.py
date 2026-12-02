# 수정(2026-12-01): 사용자 결정 "R2 + R1 + C1 관문" — 새 파일. 판정 규칙은 docs/nusc_map_gap_audit_20261201.md §7 에 결과 전에 등록한 그대로다.
"""사용: python tools/map_gap/decide.py {R2|R1|C1} [--root results/nusc_map_gap_gate_20261201]
입력: <root>/eval_<arm>_s<seed>/summary.json (tools/nusc_trainsub_eval.py eval 산출, 보류 175 장면)
  arm: s1_B, s1_R1, s1_G, s1_Gshuf, s1_Goff, s2_B, s2_R2. 시드 0·1·2 전부 있어야 판정(하나라도 없으면 판정하지 않고 멈춤).
출력: <root>/verdict_<cand>.json, 화면 요약. 규칙을 바꾸지 않는다(사전 등록)."""
import argparse
import json
import os
import statistics
import sys

SEEDS = (0, 1, 2)
FLOOR = dict(map_mAP=0.005, det_mAP=0.005, NDS=0.005, AMOTA=0.01)
MIN_GAIN = 0.005
L2_TOL = 0.005


def load(root, arm):
    out = {}
    for s in SEEDS:
        p = f"{root}/eval_{arm}_s{s}/summary.json"
        if not os.path.exists(p):
            sys.exit(f"없음: {p} — 판정하지 않음")
        d = json.load(open(p))
        if d.get("n") != 7034 or d.get("n_scenes") != 175 or d.get("scene_stride") != 4:
            sys.exit(f"{p}: 판정 분할이 아니다(n={d.get('n')}, scenes={d.get('n_scenes')})")
        out[s] = d
    return out


def sd(vals):
    return statistics.stdev(vals) if len(vals) > 1 else 0.0


def delta(A, B, k):
    return [A[s][k] - B[s][k] for s in SEEDS]


def mean(x):
    return sum(x) / len(x)


def deltas_vs(A, B, base_for_noise):
    r = {}
    for k in FLOOR:
        d = delta(A, B, k)
        dl = max(FLOOR[k], sd([base_for_noise[s][k] for s in SEEDS]))
        r[k] = dict(per_seed=d, mean=mean(d), delta_noise=dl)
    return r


def gain_rule(r):
    m = r["map_mAP"]
    c = dict(mean_ge_min=m["mean"] >= MIN_GAIN, mean_gt_noise=m["mean"] > m["delta_noise"], every_seed=all(x > 0 for x in m["per_seed"]))
    return c


def protect_rule(r):
    return {k: r[k]["mean"] >= -r[k]["delta_noise"] for k in ("det_mAP", "NDS", "AMOTA")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cand", choices=["R2", "R1", "C1"])
    ap.add_argument("--root", default="results/nusc_map_gap_gate_20261201")
    a = ap.parse_args()
    R = a.root
    v = dict(cand=a.cand, rules="docs/nusc_map_gap_audit_20261201.md §7", seeds=list(SEEDS), floors=FLOOR, min_gain=MIN_GAIN)
    if a.cand == "R2":
        S1, B2, R2 = load(R, "s1_B"), load(R, "s2_B"), load(R, "s2_R2")
        eros = delta(B2, S1, "map_mAP")
        v["precondition_erosion"] = dict(per_seed=eros, mean=mean(eros), need_mean_le=-FLOOR["map_mAP"])
        r = deltas_vs(R2, B2, B2)
        l2 = delta(R2, B2, "L2_avg")
        v["deltas"] = r
        v["L2_avg"] = dict(per_seed=l2, mean=mean(l2), tol=L2_TOL)
        g, p = gain_rule(r), protect_rule(r)
        v["checks"] = dict(gain=g, protect=p, l2=mean(l2) <= L2_TOL)
        if mean(eros) > -FLOOR["map_mAP"]:
            v["verdict"] = "판단 불가(전제 실패: 갈래 B 2단계가 1단계보다 지도를 깎지 않음 — 짧은 1단계라 침식이 재현되지 않음)"
        else:
            v["verdict"] = "통과" if all(g.values()) and all(p.values()) and v["checks"]["l2"] else "실패"
    elif a.cand == "R1":
        B, X = load(R, "s1_B"), load(R, "s1_R1")
        r = deltas_vs(X, B, B)
        g, p = gain_rule(r), protect_rule(r)
        v.update(deltas=r, checks=dict(gain=g, protect=p))
        v["verdict"] = "통과" if all(g.values()) and all(p.values()) else "실패"
    else:
        B, G, S, O = load(R, "s1_B"), load(R, "s1_G"), load(R, "s1_Gshuf"), load(R, "s1_Goff")
        rGB = deltas_vs(G, B, B)
        rGS = deltas_vs(G, S, B)
        g, p = gain_rule(rGB), protect_rule(rGB)
        lang = dict(mean_gt_noise=rGS["map_mAP"]["mean"] > rGS["map_mAP"]["delta_noise"],
                    every_seed=all(x > 0 for x in rGS["map_mAP"]["per_seed"]))
        v.update(deltas_G_vs_B=rGB, deltas_G_vs_Gshuf=rGS, deltas_Gshuf_vs_B=deltas_vs(S, B, B), deltas_Goff_vs_B=deltas_vs(O, B, B),
                 checks=dict(gain=g, protect=p, language_share=lang))
        if all(g.values()) and all(p.values()) and all(lang.values()):
            v["verdict"] = "통과(교사 기여 — 기하 편향 + 실제 교사 > 섞은 교사)"
        elif all(g.values()) and all(p.values()):
            v["verdict"] = "실패(G > B 이지만 G − G-shuf 가 잡음 안 → 기하 편향만의 이득, 교사 기여로 주장 불가 — 채택 안 함)"
        else:
            v["verdict"] = "실패"
    for arm in ("s1_B", "s1_R1", "s1_G", "s1_Gshuf", "s1_Goff", "s2_B", "s2_R2"):
        ps = [f"{R}/eval_{arm}_s{s}/summary.json" for s in SEEDS]
        if all(os.path.exists(p) for p in ps):
            ds = [json.load(open(p)) for p in ps]
            v.setdefault("arms", {})[arm] = {k: [d[k] for d in ds] for k in
                                            ("map_mAP", "ped_crossing", "divider", "boundary", "det_mAP", "NDS", "AMOTA", "L2_avg")}
    out = f"{R}/verdict_{a.cand}.json"
    json.dump(v, open(out, "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v[k] for k in ("cand", "verdict", "checks")}, ensure_ascii=False, indent=1))
    print("기록:", out)


if __name__ == "__main__":
    main()
