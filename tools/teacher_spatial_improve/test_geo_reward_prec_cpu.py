# 수정(2026-12-02): 새 파일 — geo_reward_prec CPU 시험(정답 ≈ 최대, 깊이 +0.5 m·속도 +1 m/s·물체 빼기/더하기·형식 위반 → 감소).
import json, os, pickle, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import geo_reward_prec as RP  # noqa: E402
ROOT = RP.GR.ROOT
rows = [json.loads(l) for l in open(os.path.join(ROOT, "results/teacher_geom_accuracy_20261201/mf_data/train_4F.jsonl"))][:900:3]
# 프로젝트 자체 생성 infos(신뢰 출처)
infos = {i["token"]: i for i in pickle.load(open(os.path.join(ROOT, "data/infos/nuscenes_infos_train.pkl"), "rb"))["infos"]}
c = dict(n=0, ne=0, dep=0, vel=0, vel_n=0, drop=0, add=0, fmt=0); Rs = []; pe = []
for r in rows:
    info = infos[r["token"]]; R, d = RP.reward(r["answer"], False, info, r["cam"]); Rs.append(R); c["n"] += 1
    if d["tp2"]: pe.append(d["pos_err"])
    c["fmt"] += RP.reward(r["answer"], True, info, r["cam"])[0] < R
    L = r["answer"].split("\n")
    if len(L) < 2:
        continue
    c["ne"] += 1
    o = L[1]; k = o.index(" d") + 2; e = o.index(" ", k)
    c["dep"] += RP.reward("\n".join([L[0], o[:k] + f"{float(o[k:e]) + 0.5:.1f}" + o[e:]] + L[2:]), False, info, r["cam"])[0] < R
    if " v(na)" not in o:
        k = o.rindex(" v(") + 3; vx = float(o[k:k + 5])
        o2 = o[:k] + f"{vx + 1.0:+05.1f}" + o[k + 5:]
        c["vel_n"] += 1; c["vel"] += RP.reward("\n".join([L[0], o2] + L[2:]), False, info, r["cam"])[0] < R
    c["drop"] += RP.reward("\n".join([f"n={len(L) - 2}"] + L[2:]), False, info, r["cam"])[0] < R
    c["add"] += RP.reward("\n".join([f"n={len(L)}"] + L[1:] + [L[1]]), False, info, r["cam"])[0] < R
c.update(R_min=float(np.min(Rs)), R_max=float(np.max(Rs)), oracle_pos_err_mean=float(np.mean(pe)))
c["PASS"] = bool(c["fmt"] == c["n"] and c["dep"] >= 0.95 * c["ne"] and c["vel"] >= 0.95 * c["vel_n"] and c["drop"] == c["ne"] and c["add"] == c["ne"])
c = {k: (v if isinstance(v, (bool, float, str)) else int(v)) for k, v in c.items()}
print(json.dumps(c)); json.dump(c, open(os.path.join(ROOT, "results/teacher_spatial_improve_20261202/test_geo_reward_prec_cpu.json"), "w"))
sys.exit(0 if c["PASS"] else 1)
