"""행동 지연·관측 잡음에 대한 정책 강건성 (CARLA 이식 차이 원인 확인): 2D 환경에서 행동을 k 스텝 늦게 적용.
  python3 rl/robust_delay.py ppo_s0 ppo+occl+rlag_s0 --delays 0,1,2,3 --eps 20"""
import sys, os, argparse, collections, numpy as np
sys.path.insert(0, "/workspace/sv/rl")
from scenario_env import ScenarioEnv
from stable_baselines3 import PPO
ap = argparse.ArgumentParser(); ap.add_argument("runs", nargs="+"); ap.add_argument("--delays", default="0,1,2,3"); ap.add_argument("--eps", type=int, default=20); ap.add_argument("--noise", type=float, default=0.0)
ap.add_argument("--kinds", default="scooter_cutin,ped_dart,moto_cross,ped_occluded,parked_clear"); a = ap.parse_args()
for run in a.runs:
    mods = set(run.rsplit("_s", 1)[0].split("+")[1:]); kw = dict(occl="occl" in mods, post="post" in mods)
    if "rlag" in mods: kw.update(cost_v="rss", cost_scale={"construction": 0.1, "construction_closure": 0.1})
    m = PPO.load(f"/workspace/sv/rl/runs_v6/{run}/model", device="cpu")
    for dl in map(int, a.delays.split(",")):
        res = {}
        for k in a.kinds.split(","):
            env = ScenarioEnv(kinds=[k], reward_v=6, **kw); S = []; T = []
            for ep in range(a.eps):
                o, _ = env.reset(seed=30000 + ep, options={"kind": k}); q = collections.deque([np.zeros(3, np.float32)] * dl); done = False
                while not done:
                    if a.noise:
                        rng = np.random.default_rng(); env.y += rng.normal(0, a.noise); env.h += rng.normal(0, a.noise / 3); env.v = max(0.0, env.v + rng.normal(0, a.noise * 2)); o = env._obs()
                    act, _ = m.predict(o, deterministic=True); q.append(act); o, r, te, tr, _ = env.step(q.popleft()); done = te or tr
                S.append(bool(env.episode_info(env._success() if te else False)["success"])); T.append(bool(tr or env.t > env.t_limit))
            res[k] = (round(np.mean(S) * 100), round(np.mean(T) * 100))
        print(run, f"delay {dl * 100} ms", {k[:10]: f"{v[0]}% (timeout {v[1]}%)" for k, v in res.items()}, flush=True)
