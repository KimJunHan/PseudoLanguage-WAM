# dense 차로 폐쇄 시간 초과 진단: 대기 중 무엇이 막는지
import sys
from expert import Hybrid
from scenario_env import ScenarioEnv
from stable_baselines3 import PPO
H = Hybrid(PPO.load("runs_v6/ppo+dense+dr+ft+occl+perc+post+rlag+road_s0/model", device="cpu"), {})
for s in [int(x) for x in sys.argv[1:]] or [0, 4]:
    kw = dict(occl=True, post=True, det_cone=30.0, perc=True, dense=True, cost_v="rss", cost_scale={"construction": 0.1, "construction_closure": 0.1})
    e = ScenarioEnv(kinds=["construction_closure"], reward_v=6, road=True, **kw); o, _ = e.reset(seed=10000 + s, options={"kind": "construction_closure"}); H.reset(); d = False
    print("seed", s, "onc", [(round(ob.x), round(ob.v, 1), ob.bp, ob.l) for ob in e.objs if ob.role == "oncoming"])
    k = 0
    while not d:
        a = H(e, o); o, r, t, tr, i = e.step(a); d = t or tr; k += 1
        if k % 30 == 0:
            onc = [(round(ob.x - e.x), round(ob.v, 1)) for ob in e.objs if ob.role == "oncoming" and ob.x - e.x > -10]
            print("  t %.0f x %.0f y %.2f v %.1f mode %s comm %s onc %s" % (e.t, e.x, e.y, e.v, H.mode, H.ex.committed, onc))
    print("  end", "ok" if i["success"] else ("coll" if e.collided else "timeout" if tr else "other"), round(e.t, 1))
