import sys, numpy as np, math
sys.path.insert(0, "/workspace/sv/rl")
from scenario_env import ScenarioEnv, LW
env = ScenarioEnv(mode="residual", reward_v=4); env.v5 = True
for k in ("construction", "construction_closure"):
    R = []; why = {}
    for s in range(30):
        o, _ = env.reset(seed=100000 + s, options={"kind": k}); done = False
        while not done:
            cones = [b for b in env.objs if b.role == "cone"]; onc = [b for b in env.objs if b.role == "oncoming"]
            near = any(-8 < c.x - env.x < 40 for c in cones)
            end = max(c.x for c in cones)
            clear = all(not (-10 < b.x - env.x < 45) for b in onc)
            off = 1.0 if (near and (clear or env.y > 1.5)) or (env.x < end + 6 and env.y > 1.5) else 0.0
            acc = 0.0
            if near and not clear and env.y < 1.0: acc = -1.0 if min(c.x for c in cones) - env.x < 25 else 0.0
            if near and env.y < 2.5 and env.y > 0.3: acc = min(acc, -0.3)
            o, r, te, tr, info = env.step(np.array([off, acc])); done = te or tr
        R.append(info)
        key = "ok" if info["success"] else ("coll" if info["collided"] else ("timeout" if not info["passed"] else "criteria"))
        why[key] = why.get(key, 0) + 1
    print(k, why, "cone_lat %.2f" % np.median([env.min_cone_lat]), "worker %.2f" % env.min_worker)
from scenario_env import corners, obb_gap, EGO_L, EGO_W
for s in range(5):
    o, _ = env.reset(seed=100000 + s, options={"kind": "construction_closure"}); done = False
    while not done:
        cones = [b for b in env.objs if b.role == "cone"]; onc = [b for b in env.objs if b.role == "oncoming"]
        near = any(-8 < c.x - env.x < 40 for c in cones); end = max(c.x for c in cones)
        clear = all(not (-10 < b.x - env.x < 45) for b in onc)
        off = 1.0 if (near and (clear or env.y > 1.5)) or (env.x < end + 6 and env.y > 1.5) else 0.0
        acc = -1.0 if (near and not clear and env.y < 1.0 and min(c.x for c in cones) - env.x < 25) else 0.0
        o, r, te, tr, info = env.step(np.array([off, acc])); done = te or tr
    E = corners(env.x, env.y, env.h, EGO_L, EGO_W)
    hit = [(b.kind, round(b.x - env.x, 1), round(b.y, 2), round(obb_gap(E, b.box()), 2)) for b in env.objs if obb_gap(E, b.box()) < 0.1]
    print("t %.1f x %.1f y %.2f v %.1f yref %.2f" % (env.t, env.x, env.y, env.v, env.y_ref), hit)
