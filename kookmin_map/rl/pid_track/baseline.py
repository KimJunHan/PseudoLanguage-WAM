# B2D PID 기준선 측정: 도시 × 시나리오(route/stop/lane_change) × 속도 × N 회, PID 만으로 WAM 형식 궤적 추종.
#   (sv 컨테이너) python3 rl/pid_track/baseline.py --port 2200 --n 10 --out rl/pid_track/results/baseline_pid
import argparse
import collections
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from track_env import TrackEnv, metrics  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--host", default="localhost")
ap.add_argument("--port", type=int, default=2200)
ap.add_argument("--towns", default="Town03,Town04,Town05,Town10HD")
ap.add_argument("--kinds", default="route,stop,lane_change")
ap.add_argument("--speeds", default="20,30,40,50")
ap.add_argument("--n", type=int, default=3, help="도시·시나리오·속도 조합당 에피소드 수")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--ctrl", default="b2d", help="b2d | pp_pid | mpc | hybrid | cascade")
ap.add_argument("--policy", default="", help="잔차 PPO 모델(zip) — --ctrl cascade 와 함께 (residual_env.features 관측)")
ap.add_argument("--out", required=True)
a = ap.parse_args()
os.makedirs(os.path.join(a.out, "logs"), exist_ok=True)

pol = None
if a.policy:
    from stable_baselines3 import PPO

    import residual_env as R
    pol = PPO.load(a.policy, device="cpu")
env = None
eps = []
t0 = time.time()
for town in a.towns.split(","):
    if env is None:
        env = TrackEnv(host=a.host, port=a.port, town=town, seed=a.seed, ctrl=a.ctrl)
    else:
        env.load(town)
    for kind in a.kinds.split(","):
        for vk in map(float, a.speeds.split(",")):
            for n in range(a.n):
                env.reset(kind, vk)
                done = False
                if pol is not None:                                   # 잔차 정책: 관측 → (Δδ, Δa)
                    env.prev_steer, prev, meta = 0.0, np.zeros(2, np.float32), env.base_action()[3]
                    env.pid.reset()
                while not done:
                    if pol is not None:
                        act = np.clip(pol.predict(R.features(env, prev, meta), deterministic=True)[0], -1, 1)
                        env.pid.res = (float(act[0]) * R.D_RES, float(act[1]) * R.A_RES)
                        prev = act
                    st, th, br, meta = env.base_action()
                    env.prev_steer = st
                    _, done = env.step(st, th, br)
                m = metrics(env.log, env.ref, env.stopped_at)
                np.savez_compressed(os.path.join(a.out, "logs", f"{town}_{kind}_{vk:.0f}_{n}.npz"),   # 틱별 신호(오프라인 분석·RL 비교용)
                                    **{k: np.array([r[k] for r in env.log]) for k in env.log[0]})
                m.update(town=town, kind=kind, v_kmh=vk, ep=n, stuck=float(env.stuck))
                eps.append(m)
                print(f"{town} {kind:11s} {vk:3.0f}km/h #{n} cte_rms {m['cte_rms']:.2f} max {m['cte_max']:.2f} turn {m['cte_turn_max']:.2f} "
                      f"v_err {m['v_err_rms']:.2f} jerk {m['jerk_rms']:.1f} alat {m['a_lat_max']:.1f} alon {m['a_lon_min']:.1f} stop {m['stop_err']:.2f} done {m['done']:.0f} ({time.time() - t0:.0f}s)", flush=True)
if env is not None and env.ego is not None:
    env.ego.destroy()
json.dump(eps, open(os.path.join(a.out, "episodes.json"), "w"), indent=0)

# 요약: 시나리오 × 속도 평균
keys = ["done", "off", "stuck", "cte_rms", "cte_p95", "cte_max", "cte_turn_max", "hdg_rms_deg", "v_err_rms", "v_over", "jerk_rms", "a_lat_max", "a_lon_min",
        "steer_rate_rms", "brake_toggles", "stop_err"]
G = collections.defaultdict(list)
for e in eps:
    G[(e["kind"], e["v_kmh"])].append(e)
    G[(e["kind"], "all")].append(e)
summ = {f"{k}|{v}": {kk: float(np.nanmean([e[kk] for e in L])) for kk in keys} | {"n": len(L)} for (k, v), L in G.items()}
json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
print("\n시나리오|속도 " + " ".join(f"{k[:10]:>10s}" for k in keys))
for g, s in summ.items():
    print(f"{g:16s} " + " ".join(f"{s[k]:10.2f}" for k in keys))
