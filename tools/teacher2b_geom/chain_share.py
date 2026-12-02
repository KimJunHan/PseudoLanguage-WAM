# 수정(2026-11-26): 관문 A 보조(보고만) — 반복 없는 행에서 끝 사슬(같은 클래스·c 이동 ≤ 15·깊이 비감소, 길이 ≥ 5) 줄이 먼 거리 과잉 생성에 차지하는 몫.
import json, sys
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/teacher_geom_pilot")); sys.path.insert(0, str(ROOT / "tools/teacher2b_geom"))
import pcg_common as P
from loop_rootcause import match_lines
E = {(r["token"], r["cam"]): r for r in map(json.loads, open(ROOT / "results/teacher_geom_pilot_20261125/data/eval_trainsubB.jsonl"))}
G = [json.loads(l) for l in open(ROOT / "results/teacher_geom_pilot_20261125/q2b/gen_eval.jsonl")]
def onset(gl, step=15):
    k = len(gl) - 1
    while k >= 1 and gl[k]["cls"] == gl[k-1]["cls"] and gl[k]["d"] >= gl[k-1]["d"] and np.hypot(gl[k]["c"][0]-gl[k-1]["c"][0], gl[k]["c"][1]-gl[k-1]["c"][1]) <= step:
        k -= 1
    return k
acc = {b: dict(n=0, tp=0, chain=0, chain_tp=0) for b in ("0-15", "15-30", "30+")}
for g in G:
    if g["hit_max"]:
        continue
    gen, _ = P.parse_answer(g["gen_text"]); gt, _ = P.parse_answer(E[(g["token"], g["cam"])]["answer"])
    m = match_lines(gen, gt); k = onset(gen); ch = len(gen) - k >= 5
    for i, (o, j) in enumerate(zip(gen, m)):
        b = "0-15" if o["d"] < 15 else ("15-30" if o["d"] < 30 else "30+")
        a = acc[b]; a["n"] += 1; a["tp"] += int(j >= 0)
        if ch and i >= k:
            a["chain"] += 1; a["chain_tp"] += int(j >= 0)
for b, a in acc.items():
    a["prec"] = a["tp"] / a["n"]; a["chain_share"] = a["chain"] / a["n"]
    a["prec_chain"] = a["chain_tp"] / max(a["chain"], 1); a["prec_without_chain"] = (a["tp"] - a["chain_tp"]) / max(a["n"] - a["chain"], 1)
print(json.dumps(acc, indent=1))
json.dump(acc, open(ROOT / "results/teacher2b_geom_20261126/gateA_chain_share_nonloop.json", "w"), indent=1)
