"""하이브리드(공사 구역 = 규칙 계획기, 그 밖 = RL 정책) 2D 평가: 8 종 × N, 콘 인지 거리별.
  python3 rl/eval_hybrid.py ppo+dr+occl+post+rlag+road_s1 50 30 [perc [cap [dense]]]"""
import sys, os, json, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scenario_env import KINDS_V3
from expert import Hybrid, run
from stable_baselines3 import PPO
name = sys.argv[1]; N = int(sys.argv[2]); RNG = float(sys.argv[3])
mods = set(name.rsplit("_s", 1)[0].split("+")[1:]); kw = dict(occl="occl" in mods, post="post" in mods, det_cone=RNG, perc=len(sys.argv) > 4 and sys.argv[4] == "perc", dense="dense" in sys.argv[4:])
if "rlag" in mods: kw.update(cost_v="rss", cost_scale={"construction": 0.1, "construction_closure": 0.1})
CAP = {} if len(sys.argv) > 5 and sys.argv[5] == "cap" else None
H = Hybrid(PPO.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs_v6", name, "model"), device="cpu"), CAP); res = {}
for k in KINDS_V3:
    C = collections.Counter(run(k, 10000 + s, road=True, expert=H, kw=kw)[0] for s in range(N)); res[k] = dict(C)
    print(f"{k:22s} SR {C['ok'] / N:.2f}  {dict(C)}", flush=True)
sr = sum(v.get("ok", 0) for v in res.values()) / (N * len(KINDS_V3)); print(f"ALL SR {sr:.3f}")
json.dump(dict(policy=name, det_cone=RNG, n=N, res=res, sr=sr), open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs_v6", name, f"hybrid_eval_c{int(RNG)}{'_perc' if kw['perc'] else ''}{'_cap' if CAP is not None else ''}{'_dense' if kw['dense'] else ''}.json"), "w"), indent=1)
