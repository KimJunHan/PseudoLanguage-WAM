"""5-seed 비교용 통계: 알고리즘별 성공률 (Wilson 95% CI, 전 seed 에피소드 합산), 충돌률, 패널티 점수, seed 간 Welch t-검정.
패널티 점수 = 시나리오별 SR × (1 − coll × (1 − p)) 평균, p = CARLA Leaderboard 위반 계수 (보행자·VRU 0.5, 차량 0.6, 정적 물체 0.65).
  python3 rl/summary_stats.py runs_v6"""
import glob, json, math, os, sys
import numpy as np
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scenario_env import KINDS_V3
P = {"ped_occluded": .5, "bike_occluded": .5, "scooter_cutin": .5, "ped_dart": .5, "moto_cross": .5,
     "construction": .65, "construction_closure": .65, "parked_clear": .6}
d = sys.argv[1] if len(sys.argv) > 1 else "runs_v6"; D = {}
for f in sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), d, "*/eval.json"))):
    D.setdefault(os.path.basename(os.path.dirname(f)).rsplit("_s", 1)[0], []).append(json.load(open(f)))
def wilson(k, n, z=1.96):
    if n == 0: return 0, 0
    p = k / n; c = (p + z * z / (2 * n)) / (1 + z * z / n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n); return c - h, c + h
def score(r): return np.mean([r[k]["sr"] * (1 - r[k]["coll"] * (1 - P[k])) for k in KINDS_V3])
order = [a for a in ("base", "sac", "ppo") if a in D]
print(f"{'scenario':22s}" + "".join(f"{a:>24s}" for a in order))
for k in KINDS_V3:
    row = f"{k:22s}"
    for a in order:
        ks = sum(round(r[k]["sr"] * r[k]["n"]) for r in D[a]); ns = sum(r[k]["n"] for r in D[a]); lo, hi = wilson(ks, ns)
        row += f"   {ks / max(ns, 1) * 100:4.0f}% [{lo * 100:3.0f},{hi * 100:3.0f}] c{np.mean([r[k]['coll'] for r in D[a]]) * 100:3.0f}%"
    print(row)
for name, fn in (("mean SR", lambda r: r["_all"]["sr"]), ("collision", lambda r: r["_all"]["coll"]), ("penalised score", score),
                 ("jerk", lambda r: np.mean([r[k]["jerk"] for k in KINDS_V3]))):
    print(f"{name:22s}" + "".join(f"{np.mean([fn(r) for r in D[a]]) * (1 if name == 'jerk' else 100):18.1f} ±{np.std([fn(r) for r in D[a]]) * (1 if name == 'jerk' else 100):4.1f}" for a in order))
print("seeds", {a: len(D[a]) for a in order})
if "sac" in D and "ppo" in D:
    for name, fn in (("mean SR", lambda r: r["_all"]["sr"]), ("penalised score", score), ("collision", lambda r: r["_all"]["coll"])):
        t, p = stats.ttest_ind([fn(r) for r in D["ppo"]], [fn(r) for r in D["sac"]], equal_var=False)
        print(f"Welch PPO vs SAC  {name:16s} t={t:+.2f} p={p:.3f}")
