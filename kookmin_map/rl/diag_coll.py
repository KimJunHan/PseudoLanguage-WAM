# dense 충돌 상대·상황 진단: python3 diag_coll.py <정책> <시나리오> [N]
import sys, collections, math
from expert import Hybrid
from scenario_env import ScenarioEnv, corners, obb_gap, EGO_L, EGO_W
from stable_baselines3 import PPO
import torch; torch.set_num_threads(1)
H = Hybrid(PPO.load(f"runs_v6/{sys.argv[1]}/model", device="cpu"), {}); kind = sys.argv[2]; N = int(sys.argv[3]) if len(sys.argv) > 3 else 50
C = collections.Counter()
for s in range(N):
    kw = dict(occl=True, post=True, det_cone=30.0, perc=True, dense=True, cost_v="rss", cost_scale={"construction": 0.1, "construction_closure": 0.1})
    e = ScenarioEnv(kinds=[kind], reward_v=6, road=True, **kw); o, _ = e.reset(seed=10000 + s, options={"kind": kind}); H.reset(); d = False
    while not d:
        a = H(e, o); o, r, t, tr, i = e.step(a); d = t or tr
    if e.collided:
        E = corners(e.x, e.y, e.h, EGO_L, EGO_W); hit = min(e.objs, key=lambda q: obb_gap(E, q.box()))
        key = f"{hit.kind}/{hit.role or '-'}"; C[key] += 1
        print(f"seed {s} hit {key} at x {e.x:.1f} y {e.y:.2f} v {e.v * 3.6:.1f} km/h, obj ({hit.x:.1f},{hit.y:.2f}) v {hit.v:.1f} mode {H.mode}")
    elif not i["success"]:
        C["fail_" + ("timeout" if tr else ("offroad" if e.x <= e.goal_x else "criteria"))] += 1
print(dict(C))
