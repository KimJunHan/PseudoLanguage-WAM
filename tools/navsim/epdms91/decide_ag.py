# 신규(2026-11-30): NAVSIM EPDMS ≥ 91 tune 관문(docs/navsim_epdms91_20261130.md §0.5) — tune_ag grid.json 들 → 고른 설정 또는 '개선 없음', + G1 진단.
"""기준 = ref|0.01(같은 실행에서 다시 잰 tune ext 절대 EPDMS, 시드별). 후보 = pcm_ag·pcm_ag_lang·heads_ag_pcm × θ(헤드는 inf 포함).
3 시드 평균 abs 최대 하나 → (평균 − 기준 평균 ≥ 0.30) 그리고 (세 시드 모두 abs > 기준 시드값) 이면 held 로. 산출 <W>/decision.json.
G1(판정에 안 씀): heads_ag_pcm 바깥 OOF 헤드 확률의 token 안 쌍 AUROC(NC·DAC·TTC) vs heads_x. --g1 일 때만(자료 적재 ≈ 2 분/시드).
사용: $NAVSIM_PY tools/navsim/epdms91/decide_ag.py <W> <grid.json> [<grid.json> ...] [--g1 <heads_oof 폴더>]
"""
import json
import os
import sys

import numpy as np

CANDS = ("pcm_ag", "pcm_ag_lang", "heads_ag_pcm")
SEEDS = ["s0", "s1", "s2"]


def g1(oof_dir):
    HERE = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.join(HERE, "..", "epdms92"))
    import common92 as K
    import stage2_lib as S2
    import scorer3 as N3
    ec_model, _ = K.ec_model_lam()
    out = {}
    for s in (0, 1, 2):
        d, EC, risk, p, pen, rule = S2.load("cur", s, "tune", ec_model)
        z = np.load(os.path.join(oof_dir, f"heads_oof_heads_ag_pcm_s{s}.npz"))
        assert np.array_equal(z["tokens"], d["tokens"]) and np.isfinite(z["P"]).all()
        P = z["P"]; valid = ~d["veto"]
        for h, js, jp, jh in (("nc", 0, 0, 0), ("dac", 1, 1, 1), ("ttc", 5, 2, 2)):
            y = (d["sub"][..., js] < 1).astype(float)
            a_new = N3.pair_auc(y, P[..., jp], valid)[0]; a_old = N3.pair_auc(y, p[..., jh], valid)[0]
            out.setdefault(h, {})[f"s{s}"] = dict(heads_ag=a_new, heads_x=a_old, delta=a_new - a_old)
    for h in out:
        out[h]["mean_delta"] = float(np.mean([out[h][s]["delta"] for s in SEEDS]))
    return out


def main():
    args = sys.argv[1:]
    oof = None
    if "--g1" in args:
        i = args.index("--g1"); oof = args[i + 1]; del args[i:i + 2]
    W, grids = args[0], args[1:]
    G = {}
    for gp in grids:
        for k, v in json.load(open(gp)).items():
            if "|" in k:
                G.setdefault(k, {}).update(v)
    ref = G["ref|0.01"]
    rv = {s: ref[s]["abs"] for s in SEEDS}
    rmean = sum(rv.values()) / 3
    rows = []
    for key, rec in G.items():
        if not all(s in rec for s in SEEDS):
            continue
        mean = sum(rec[s]["abs"] for s in SEEDS) / 3
        rows.append(dict(key=key, cand=key.split("|")[0] in CANDS, mean=mean, vs_ref=mean - rmean,
                         per_seed_vs_ref=[rec[s]["abs"] - rv[s] for s in SEEDS],
                         sub_mean={q: sum(rec[s]["sub"][q] for s in SEEDS) / 3 for q in rec["s0"]["sub"]},
                         switch=sum(rec[s]["switch"] for s in SEEDS) / 3))
    rows.sort(key=lambda c: -c["mean"])
    cands = [r for r in rows if r["cand"]]
    best = cands[0]
    ok = best["vs_ref"] >= 0.30 and all(x > 0 for x in best["per_seed_vs_ref"])
    twin = None
    if best["key"].startswith("pcm_ag_lang|") and best["key"].replace("pcm_ag_lang|", "pcm_ag|") in G:
        tk = best["key"].replace("pcm_ag_lang|", "pcm_ag|")
        twin = dict(key=tk, lang_minus_nolang=[G[best["key"]][s]["abs"] - G[tk][s]["abs"] for s in SEEDS])
    out = dict(ref=dict(per_seed=rv, mean=rmean), best=best, go_held=bool(ok), lang_twin=twin, ranking=rows)
    json.dump(out, open(os.path.join(W, "decision.json"), "w"), indent=1, ensure_ascii=False)
    print(f"기준 ref|0.01 평균 {rmean:.3f} {rv}")
    for c in rows[:20]:
        print(f"  {'*' if c['cand'] else ' '} {c['key']:24s} {c['mean']:.3f} vs ref {c['vs_ref']:+.3f} 시드 {[round(x, 3) for x in c['per_seed_vs_ref']]} 교체 {c['switch']:.0f}%")
    if twin:
        print("  언어 쌍둥이:", twin)
    print("TUNE_GATE_PASS → held 1 회" if ok else "TUNE_GATE_FAIL — held 를 읽지 않음", best["key"], flush=True)
    if oof:   # 진단(판정 뒤에 계산 — 판정에 영향 없음)
        out["g1"] = g1(oof)
        json.dump(out, open(os.path.join(W, "decision.json"), "w"), indent=1, ensure_ascii=False)
        for h, r in out["g1"].items():
            print(f"  G1 {h}: Δ평균 {r['mean_delta']:+.3f} " + " ".join(f"{s} {r[s]['heads_ag']:.3f}/{r[s]['heads_x']:.3f}" for s in SEEDS))
    return 0


if __name__ == "__main__":
    sys.exit(main())
