# 수정(2026-11-26): PCG v2 자료 점검(CPU) — v1 과 같은 행·같은 물체(순서만 다름), 왕복 파싱, u 순서, 토큰 길이.
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools/teacher_geom_pilot")); sys.path.insert(0, str(ROOT / "tools/teacher2b_geom/pcgv2"))
import pcg_common as P1
import pcg_common_v2 as P2
out = {}
for name in ("train_foldA", "eval_trainsubB"):
    A = [json.loads(l) for l in open(ROOT / f"results/teacher_geom_pilot_20261125/data/{name}.jsonl")]
    B = [json.loads(l) for l in open(ROOT / f"results/teacher2b_geom_20261126/pcgv2/data/{name}.jsonl")]
    assert len(A) == len(B)
    bad = dict(key=0, objset=0, roundtrip=0, order=0, count=0, other_fields=0)
    for a, b in zip(A, B):
        bad["key"] += (a["token"], a["cam"]) != (b["token"], b["cam"])
        bad["other_fields"] += any(a[k] != b[k] for k in ("img", "K", "s2l_R", "s2l_t", "n_obj", "scene"))
        o1, e1 = P1.parse_answer(a["answer"]); o2, e2, nd = P2.parse_answer(b["answer"], with_count=True)
        key = lambda o: (o["cls"], o["b"], o["c"], o["d"])
        bad["objset"] += sorted(map(key, o1)) != sorted(map(key, o2))
        bad["roundtrip"] += (e2 != 0) or P2.format_answer([dict(o, cls=o["cls"]) for o in o2]) != b["answer"]
        bad["order"] += any(o2[i]["c"][0] < o2[i - 1]["c"][0] for i in range(1, len(o2)))
        bad["count"] += nd != len(o2)
    out[name] = dict(n=len(B), **bad)
# 토큰 길이
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("/home1/irteam/data-vol1/src/HiP-AD/ckpts/qwen2-vl-2b")
B = [json.loads(l) for l in open(ROOT / "results/teacher2b_geom_20261126/pcgv2/data/train_foldA.jsonl")]
L = sorted(len(tok(b["answer"], add_special_tokens=False)["input_ids"]) for b in B[::5])
A = [json.loads(l) for l in open(ROOT / "results/teacher_geom_pilot_20261125/data/train_foldA.jsonl")]
L1 = sorted(len(tok(a["answer"], add_special_tokens=False)["input_ids"]) for a in A[::5])
out["answer_tokens_v2_max_p50"] = [L[-1], L[len(L) // 2]]; out["answer_tokens_v1_max_p50"] = [L1[-1], L1[len(L1) // 2]]
out["prompt_tokens_v1_v2"] = [len(tok(P1.PROMPT)["input_ids"]), len(tok(P2.PROMPT)["input_ids"])]
print(json.dumps(out, indent=1))
json.dump(out, open(ROOT / "results/teacher2b_geom_20261126/pcgv2/data/check_format_v2.json", "w"), indent=1)
