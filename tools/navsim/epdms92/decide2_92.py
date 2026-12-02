# 신규(2026-11-30): NAVSIM EPDMS ≥ 92 §7.2 고르기 규칙(문서 §7.4) — tune2_92 grid.json 두 개(cur·new) → 고른 설정 또는 '개선 없음'.
"""기준 = cur ref|0.01 (같은 코드로 다시 잰 tune ext 절대 EPDMS, 시드별). 후보 = cur{map,pool_ctx_map,heads_map}×θ, new ref|0.01,
new{map,pool_ctx_map,heads_map}×θ. 3 시드 평균 abs 최대 하나 → (평균 − 기준 평균 ≥ 0.30) 그리고 (세 시드 모두 abs > 기준 시드값) 이면 held 로.
산출 stage2/decision.json.
"""
import json
import os
import sys

ST = "results/navsim_epdms92_20261127/stage2"


def main():
    G = {m: json.load(open(os.path.join(ST, f"tune2_{m}", "grid.json"))) for m in ("cur", "new")}
    ref = G["cur"]["ref|0.01"]
    seeds = ["s0", "s1", "s2"]
    rv = {s: ref[s]["abs"] for s in seeds}
    rmean = sum(rv.values()) / 3
    cands = []
    for m in ("cur", "new"):
        for key, rec in G[m].items():
            if "|" not in key or not all(s in rec for s in seeds):
                continue
            v = key.split("|")[0]
            if v == "ref" and not (m == "new" and key == "ref|0.01"):
                continue
            if v == "pool_ctx":
                continue
            mean = sum(rec[s]["abs"] for s in seeds) / 3
            cands.append(dict(model=m, key=key, mean=mean, vs_ref=mean - rmean, per_seed_vs_ref=[rec[s]["abs"] - rv[s] for s in seeds],
                              sub_mean={q: sum(rec[s]["sub"][q] for s in seeds) / 3 for q in rec["s0"]["sub"]}))
    cands.sort(key=lambda c: -c["mean"])
    best = cands[0]
    ok = best["vs_ref"] >= 0.30 and all(x > 0 for x in best["per_seed_vs_ref"])
    out = dict(ref=dict(per_seed=rv, mean=rmean, base_c={m: {s: G[m][f"base_{s}"]["epdms"] for s in seeds} for m in G}),
               best=best, go_held=bool(ok), ranking=cands[:15], n_cands=len(cands))
    json.dump(out, open(os.path.join(ST, "decision.json"), "w"), indent=1, ensure_ascii=False)
    print(f"기준 cur ref|0.01 평균 {rmean:.3f} {rv}")
    for c in cands[:12]:
        print(f"  {c['model']:3s} {c['key']:22s} {c['mean']:.3f} vs ref {c['vs_ref']:+.3f} 시드 {[round(x, 3) for x in c['per_seed_vs_ref']]}")
    print("held 로 올림" if ok else "개선 없음(§7.2 규칙 미달) — held 를 읽지 않음", best["model"], best["key"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
