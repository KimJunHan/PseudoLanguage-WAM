# dense parked_clear 속도 궤적 진단
import sys
from expert import Hybrid
from scenario_env import ScenarioEnv
from stable_baselines3 import PPO
H = Hybrid(PPO.load("runs_v6/ppo+dense+dr+ft+occl+perc+post+rlag+road_s0/model", device="cpu"), {})
kind = sys.argv[1] if len(sys.argv) > 1 else "parked_clear"
for s in [1, 4]:
    kw = dict(occl=True, post=True, det_cone=30.0, perc=True, dense=True, cost_v="rss", cost_scale={"construction": 0.1, "construction_closure": 0.1})
    e = ScenarioEnv(kinds=[kind], reward_v=6, road=True, **kw); o, _ = e.reset(seed=10000 + s, options={"kind": kind}); H.reset(); d = False
    print("seed", s, "objs", [(ob.kind, ob.role, round(ob.x), round(ob.y, 1)) for ob in e.objs], "goal", e.goal_x, "vc", round(e.v_cruise, 1))
    k = 0
    while not d:
        a = H(e, o); o, r, t, tr, i = e.step(a); d = t or tr; k += 1
        if k % 15 == 0: print("  t %.1f x %.0f v %.1f y %.2f mode %s" % (e.t, e.x, e.v, e.y, H.mode))
