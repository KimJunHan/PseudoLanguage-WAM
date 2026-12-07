"""rl/runs/*/eval.json → 알고리즘별 시나리오 성공률(시드 평균±표준편차), 충돌률, 잔차 크기"""
import glob, json, os, numpy as np, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scenario_env import KINDS, KINDS_V3
D = {}
for f in sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), (sys.argv[1] if len(sys.argv) > 1 else "runs") + "/*/eval.json"))):
    al = os.path.basename(os.path.dirname(f)).rsplit("_s", 1)[0]; D.setdefault(al, []).append(json.load(open(f)))
order = [a for a in ("base", "sac", "ppo", "arpo") if a in D]
name = {"base": "모델+PID", "sac": "SAC 잔차", "ppo": "PPO 잔차", "arpo": "α-RPO"}
print(f"{'scenario':22s}" + "".join(f"{name[a]:>16s}" for a in order))
KS = [k for k in KINDS_V3 if any(k in r for v in D.values() for r in v)]
for k in KS + ["_all"]:
    row = f"{k if k != '_all' else '== 평균 성공률':22s}"
    for a in order:
        v = [r[k]["sr"] for r in D[a]]; row += f"{np.mean(v) * 100:10.0f}%±{np.std(v) * 100:3.0f}"
    print(row)
print(f"{'충돌률':22s}" + "".join(f"{np.mean([r['_all']['coll'] for r in D[a]]) * 100:15.0f}%" for a in order))
print(f"{'시드 수':22s}" + "".join(f"{len(D[a]):16d}" for a in order))
