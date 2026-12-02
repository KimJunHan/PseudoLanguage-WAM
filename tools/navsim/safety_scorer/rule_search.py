# 수정(2026-11-17): heads_v3 규칙 선택 — 신규 파일. **학습 창의 보정 분할(10 %)만** 읽는다(보류 5,000 창 미사용).
"""후보 = (헤드 체크포인트) × (규칙 A·B, 비교용 T) × 격자. 선택 기준(실행 전 고정):
  제약: 보정 분할에서 EP 하락 ≤ 0.5 점 ∧ 덮어쓰기 비율 ≤ 10 %.
  제약을 만족하는 후보 중 보정 분할 EPDMS 최대. 단, 최선과 0.10 점 이내인 후보가 있으면 더 단순한 쪽을 고른다
  (단순함 순서: 헤드 v1 < 헤드 확장(c); 규칙 A < B), 그 안에서는 덮어쓰기 비율이 낮은 쪽.
  제약을 만족하는 후보가 없으면 "없음"으로 보고(완화하지 않음).
격자: τ ∈ {0.02, 0.03, 0.05, 0.07, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50}, δ ∈ {0, 0.02, 0.05, 0.10, 0.20, 0.30}, λ ∈ {0.5, 1, 2, 4}(B 만).
산출: <out>/rule_search.json(모든 후보의 보정 분할 지표, 선택, 기준).
사용: python tools/navsim/safety_scorer/rule_search.py --heads name=<heads.pt> [name2=<...>] --out <dir>
"""
import argparse
import itertools
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import rules as RU  # noqa: E402
from train_heads import calib_mask  # noqa: E402

TAUS = [0.02, 0.03, 0.05, 0.07, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50]
DELTAS = [0.0, 0.02, 0.05, 0.10, 0.20, 0.30]
LAMS = [0.5, 1.0, 2.0, 4.0]
EP_DROP_MAX, OVR_MAX, SIMPLER_WITHIN = 0.5, 0.10, 0.10


def calib_probs(ckpath, cache):
    ck = torch.load(ckpath, map_location="cpu", weights_only=True)
    key = tuple(ck["train_dirs"])
    if key not in cache:
        d = C.concat([C.load_dir(p) for p in ck["train_dirs"]])
        cm = calib_mask(d["tokens"])
        cache[key] = {k: v[cm] for k, v in d.items()}
    ca = cache[key]
    m = C.SafetyHeads(n_extra=int(ck.get("n_extra", 0)))
    m.load_state_dict(ck["state_dict"])
    z = C.predict_logits(m, ca)
    T = np.array([ck["temperatures"][h] for h in C.HEADS])
    return ca, 1 / (1 + np.exp(-z / T))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heads", nargs="+", required=True, help="이름=heads.pt, 단순한 순서대로")
    ap.add_argument("--v2-thresholds", default=None, help="비교용 heads_v2 thresholds.json(첫 헤드에 적용)")
    ap.add_argument("--heldout-tokens", default="results/navsim_headroom_20261116/tokens_5000.npz")
    ap.add_argument("--only-rule", choices=["A", "B"], default=None, help="수정(2026-11-17): 이 규칙만 후보(safe 체크포인트 = A)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(12)
    ho = set(np.load(a.heldout_tokens)["tokens"].astype(str))
    cache, rows = {}, []
    base = None
    for hi, spec in enumerate(a.heads):
        name, path = spec.split("=", 1)
        ca, p = calib_probs(path, cache)
        if ho & set(ca["tokens"]):
            raise SystemExit("보정 분할에 보류 token")
        args = (p, ca["resc"], ca["veto"], ca["sel"], ca["L"])
        b = RU.stats(ca["sel"], ca["sel"], ca["epdms"], ca["sub"])
        base = base or b
        for tau, delta in itertools.product(TAUS, DELTAS):
            prm = dict(tau=tau, delta=delta)
            rows.append(dict(heads=name, head_rank=hi, rule="A", rule_rank=0, params=prm,
                             **RU.stats(RU.apply("A", prm, *args), ca["sel"], ca["epdms"], ca["sub"])))
            for lam in LAMS:
                prm = dict(tau=tau, delta=delta, lam=lam)
                rows.append(dict(heads=name, head_rank=hi, rule="B", rule_rank=1, params=prm,
                                 **RU.stats(RU.apply("B", prm, *args), ca["sel"], ca["epdms"], ca["sub"])))
        if hi == 0 and a.v2_thresholds:
            th = json.load(open(a.v2_thresholds))["thresholds"]
            prm = dict(th=[th[h] for h in C.HEADS])
            rows.append(dict(heads=name, head_rank=hi, rule="T(v2)", rule_rank=9, params=prm,
                             **RU.stats(RU.apply("T", prm, *args), ca["sel"], ca["epdms"], ca["sub"])))
    for r in rows:
        r["d_epdms"] = r["epdms"] - base["epdms"]; r["d_ep"] = r["ep"] - base["ep"]
        r["feasible"] = (r["d_ep"] >= -EP_DROP_MAX) and (r["override"] <= OVR_MAX) and r["rule"] in ((a.only_rule,) if a.only_rule else ("A", "B"))
    feas = [r for r in rows if r["feasible"]]
    chosen = None
    if feas:
        best = max(r["epdms"] for r in feas)
        near = [r for r in feas if r["epdms"] >= best - SIMPLER_WITHIN]
        chosen = min(near, key=lambda r: (r["head_rank"], r["rule_rank"], r["override"], -r["epdms"]))
    def top(rule, heads):
        c = [r for r in rows if r["rule"] == rule and r["heads"] == heads and r["feasible"]]
        return max(c, key=lambda r: r["epdms"]) if c else None
    names = [s.split("=", 1)[0] for s in a.heads]
    summary = dict(base=base, n_calib=int(len(next(iter(cache.values()))["tokens"])),
                   best_feasible={f"{h}/{ru}": top(ru, h) for h in names for ru in ("A", "B")},
                   best_unconstrained={f"{h}/{ru}": max((r for r in rows if r["rule"] == ru and r["heads"] == h), key=lambda r: r["epdms"])
                                       for h in names for ru in ("A", "B")},
                   v2_rule_on_calib=next((r for r in rows if r["rule"] == "T(v2)"), None), chosen=chosen,
                   criterion=f"EP 하락 ≤ {EP_DROP_MAX} ∧ 덮어쓰기 ≤ {OVR_MAX}; EPDMS 최대, {SIMPLER_WITHIN} 점 이내면 단순한 쪽(v1 헤드<확장, A<B), 그다음 덮어쓰기 낮은 쪽")
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "rule_search.json"), "w") as f:
        json.dump(dict(summary=summary, only_rule=a.only_rule, heads={s.split("=", 1)[0]: os.path.abspath(s.split("=", 1)[1]) for s in a.heads}, rows=rows),
                  f, indent=1, ensure_ascii=False)
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
