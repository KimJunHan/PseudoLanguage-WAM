"""공사·폐쇄 실패 원인 분해: 학습된 정책을 결정적으로 돌려 실패를 (충돌 상대 / 콘 이격 / 작업자 이격 / 시간 초과 / 도로 이탈) 로 나눔.
  python3 rl/diag_fail.py runs_v6/ppo+occl+rlag_s0 [--eps 50] [--mods occl,rlag]"""
import sys, json, argparse, collections, numpy as np
sys.path.insert(0, "/workspace/sv/rl")
from scenario_env import ScenarioEnv
from stable_baselines3 import PPO
ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("--eps", type=int, default=50); ap.add_argument("--mods", default="occl,rlag")
ap.add_argument("--kinds", default="construction,construction_closure"); a = ap.parse_args()
M = set(a.mods.split(",")); kw = dict(occl="occl" in M, post="post" in M)
if "rlag" in M: kw.update(cost_v="rss", cost_scale={"construction": 0.1, "construction_closure": 0.1})
model = PPO.load(f"/workspace/sv/rl/{a.run}/model", device="cpu"); out = {}
for k in a.kinds.split(","):
    env = ScenarioEnv(kinds=[k], reward_v=6, **kw); C = collections.Counter(); ex = collections.defaultdict(list)
    for ep in range(a.eps):
        o, _ = env.reset(seed=10_000 + ep, options={"kind": k}); done = False; ent_t = None; col_with = None
        while not done:
            act, _ = model.predict(o, deterministic=True); o, r, term, trunc, info = env.step(act); done = term or trunc
            if ent_t is None and env.y > 1.0: ent_t = env.t
        inf = env.episode_info(env._success() if term else False)
        if env.collided:
            # 가장 가까운 물체로 충돌 상대 추정
            d = sorted(env.objs, key=lambda o_: abs(o_.x - env.x) + abs(o_.y - env.y)); why = "coll_" + d[0].role
        elif inf["success"]: why = "success"
        elif trunc or env.t > env.t_limit: why = "timeout_" + ("entered" if ent_t is not None else "never_entered")
        elif env.x <= env.goal_x: why = "offroad"
        elif env.min_cone_lat < 0.5: why = "cone_clear<0.5"
        elif env.min_worker < 1.5: why = "worker_clear<1.5"
        else: why = "other"
        C[why] += 1; ex[why].append(dict(t=round(env.t, 1), ent=ent_t and round(ent_t, 1), cone=round(env.min_cone_lat, 2), worker=round(env.min_worker, 2)))
    out[k] = dict(C); print(k, dict(C)); [print("   ", w, v[:4]) for w, v in ex.items()]
json.dump(out, open(f"/workspace/sv/rl/{a.run}/diag_fail.json", "w"), indent=1)
