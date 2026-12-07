"""정책 실패 분해 (2D): 시나리오별 성공 / 충돌 / 시간 초과 / 판정 실패(TTC·콘 이격) / 도로 이탈, 그리고 회피 가능(avoidable) 비율.
  python3 rl/diag_fail2.py ppo+dr+occl+post+rlag+road_s1 [n]"""
import sys, os, collections, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scenario_env import ScenarioEnv, KINDS_V3, LW, EGO_W
from stable_baselines3 import PPO
name = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 50
if name == "base": m = None; kw = {}
else:
    mods = set(name.rsplit("_s", 1)[0].split("+")[1:]); kw = dict(occl="occl" in mods, post="post" in mods, road="road" in mods)
    if "rlag" in mods: kw.update(cost_v="rss", cost_scale={"construction": 0.1, "construction_closure": 0.1})
    m = PPO.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs_v6", name, "model"), device="cpu")
if len(sys.argv) > 3: kw["road"] = sys.argv[3] == "road"
for k in KINDS_V3:
    C = collections.Counter(); av = 0; sr_av = 0
    for s in range(N):
        e = ScenarioEnv(kinds=[k], reward_v=6, **kw); o, _ = e.reset(seed=10000 + s, options={"kind": k}); d = False
        while not d:
            a = np.zeros(3) if m is None else m.predict(o, deterministic=True)[0]; o, r, t, tr, i = e.step(a); d = t or tr
        if i["success"]: c = "ok"
        elif e.collided: c = "coll"
        elif tr: c = "timeout"
        elif e.x <= e.goal_x: c = "offroad"
        else: c = "criteria"
        C[c] += 1; av += e.avoidable; sr_av += e.avoidable and c == "ok"
    print(f"{k:22s} " + " ".join(f"{a}:{C[a]:2d}" for a in ("ok", "coll", "timeout", "criteria", "offroad")) + f"  avoidable {av}/{N}  SR|avoidable {sr_av / max(av, 1):.2f}", flush=True)
