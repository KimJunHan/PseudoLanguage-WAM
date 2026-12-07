import sys, time, numpy as np
sys.path.insert(0, "/workspace/sv/rl")
from scenario_env import ScenarioEnv, KINDS
env = ScenarioEnv(mode="base"); t0 = time.time(); steps = 0
for k in KINDS:
    R = []
    for s in range(30):
        o, _ = env.reset(seed=1000 + s, options={"kind": k}); done = False
        while not done:
            o, r, te, tr, info = env.step(np.zeros(2)); steps += 1; done = te or tr
        R.append(info)
    av = [i for i in R if i["avoidable"] or k not in ("ped_occluded","bike_occluded","scooter_cutin","ped_dart","moto_cross")]
    print(f"{k:22s} SR {np.mean([i['success'] for i in av]):.2f} (n={len(av)}) coll {np.mean([i['collided'] for i in R]):.2f} passed {np.mean([i['passed'] for i in R]):.2f} minTTC {np.median([i['min_ttc'] for i in R]):.2f} t {np.mean([i['time'] for i in R]):.1f}")
print(f"{steps / (time.time() - t0):.0f} steps/s")
