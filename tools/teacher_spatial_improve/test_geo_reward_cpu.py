# 수정(2026-12-02): 새 파일 — geo_reward CPU 단위 시험(정답 = 최대 보상, 흔들기·빼기·더하기·형식 위반 → 감소).
import json
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import geo_reward as GR  # noqa: E402
M = GR.M

ROOT = GR.ROOT
rows = [json.loads(l) for l in open(os.path.join(ROOT, "results/teacher_geom_accuracy_20261201/mf_data/train_1F.jsonl"))][:600:3]
infos = {i["token"]: i for i in pickle.load(open(os.path.join(ROOT, "data/infos/nuscenes_infos_train.pkl"), "rb"))["infos"]}
res = dict(n=0, oracle_max=0, drop_lt=0, add_lt=0, shift_lt=0, fmt_lt=0, n_nonempty=0, oracle_R=[])
for r in rows:
    info = infos[r["token"]]
    R, d = GR.reward(r["answer"], False, info, r["cam"])
    res["n"] += 1; res["oracle_R"].append(R)
    res["oracle_max"] += abs(R - 1.5) < 1e-6
    lines = r["answer"].split("\n")
    if len(lines) > 1:
        res["n_nonempty"] += 1
        # 한 물체 빼기(개수 줄도 맞춤 → 형식 위반 아님)
        drop = "\n".join([f"n={len(lines) - 2}"] + lines[2:])
        res["drop_lt"] += GR.reward(drop, False, info, r["cam"])[0] < R
        # 같은 물체 중복 더하기
        add = "\n".join([f"n={len(lines)}"] + lines[1:] + [lines[1]])
        res["add_lt"] += GR.reward(add, False, info, r["cam"])[0] < R
        # 깊이 +3 m(첫 물체)
        o = lines[1]; k = o.index(" d") + 2; e = o.index(" ", k)
        dd = float(o[k:e]) + 3.0
        sh = "\n".join([lines[0], o[:k] + f"{dd:.1f}" + o[e:]] + lines[2:])
        res["shift_lt"] += GR.reward(sh, False, info, r["cam"])[0] < R
    res["fmt_lt"] += GR.reward(r["answer"], True, info, r["cam"])[0] < R
res["oracle_R_min"] = float(np.min(res.pop("oracle_R")))
ok = (res["oracle_max"] == res["n"] and res["fmt_lt"] == res["n"] and res["drop_lt"] == res["n_nonempty"]
      and res["add_lt"] == res["n_nonempty"] and res["shift_lt"] >= 0.95 * res["n_nonempty"])
res["PASS"] = bool(ok)
print(json.dumps(res, indent=1))
out = os.path.join(ROOT, "results/teacher_spatial_improve_20261202/test_geo_reward_cpu.json")
json.dump(res, open(out, "w"), indent=1)
sys.exit(0 if ok else 1)
