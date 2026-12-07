"""보고서용 2D 시험 묶음: 정책 하나를 기본·dense 시나리오 8 종 × N 회(고정 시드)로 돌려 에피소드별 지표를 JSON 으로 남긴다.
report/test_report/run_tests.sh 가 부르고, report/test_report/build_report.py 가 읽는다.
  (sv 컨테이너) python3 rl/eval_suite.py --policy ppo+dr+ft+occl+perc+post+rlag+road_s0 --out report/test_report/results/final_s0 [--n 50] [--sets base,dense] [--pid]
--policy : rl/runs_v6/<이름>/model.zip (이름의 '+모듈' 로 환경 옵션을 정함: occl, post, perc, rlag ...). 'pid' = 기반 제어기(PID)만.
평가 조건 (최종 시스템과 같음): 하이브리드 = 공사 구역은 규칙 계획기, 그 밖은 RL / 콘 인지 30 m / HiP-AD 형 인지 오차(perc) / 가림 속도 제한(cap) / 연석 도로."""
import argparse, collections, json, math, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch; torch.set_num_threads(1)                    # 작은 MLP 추론: 스레드 많으면 CPU 만 잡아먹음 (CARLA 와 같이 돌 때 fps 저하)
from scenario_env import KINDS_V3, ScenarioEnv
from expert import Hybrid

ap = argparse.ArgumentParser()
ap.add_argument("--policy", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=50); ap.add_argument("--seed0", type=int, default=10000)
ap.add_argument("--sets", default="base,dense"); ap.add_argument("--det_cone", type=float, default=30.0)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
RUNS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs_v6")


def make(name):
    """정책 → (행동 함수, 환경 옵션)"""
    if name == "pid":
        return None, dict(occl=True, post=True, perc=True)
    from stable_baselines3 import PPO
    mods = set(name.rsplit("_s", 1)[0].split("+")[1:])
    kw = dict(occl="occl" in mods, post="post" in mods, perc=True)
    if "rlag" in mods: kw.update(cost_v="rss", cost_scale={"construction": 0.1, "construction_closure": 0.1})
    return Hybrid(PPO.load(os.path.join(RUNS, name, "model"), device="cpu"), {}), kw


H, KW = make(a.policy)


def episode(kind, seed, dense):
    e = ScenarioEnv(kinds=[kind], reward_v=6, road=True, det_cone=a.det_cone, dense=dense, mode="base" if H is None else "residual", **KW)
    o, _ = e.reset(seed=seed, options={"kind": kind}); d = False
    if H is not None: H.reset()
    act = np.zeros(e.action_space.shape, np.float32)
    while not d:
        o, r, t, tr, i = e.step(H(e, o) if H is not None else act); d = t or tr
    c = "ok" if i["success"] else ("coll" if e.collided else ("timeout" if tr else ("offroad" if e.x <= e.goal_x else "criteria")))
    return dict(kind=kind, seed=seed, outcome=c, success=int(c == "ok"), collided=int(e.collided), avoidable=int(e.avoidable),
                min_ttc=round(min(e.min_ttc, 99.0), 2), min_gap=round(min(e.min_gap, 99.0), 2), v_impact_kmh=round(e.v_impact * 3.6, 1),
                time=round(e.t, 1), cost=round(e.cost, 2), jerk_rms=round(i["jerk_rms"], 2),
                min_cone_lat=round(min(getattr(e, "min_cone_lat", 99.0), 99.0), 2), min_worker=round(min(getattr(e, "min_worker", 99.0), 99.0), 2))


out = dict(policy=a.policy, n=a.n, seed0=a.seed0, det_cone=a.det_cone, date=time.strftime("%Y-%m-%d %H:%M"), sets={})
for sname in a.sets.split(","):
    t0 = time.time(); eps = []
    for k in KINDS_V3:
        E = [episode(k, a.seed0 + s, sname == "dense") for s in range(a.n)]; eps += E
        C = collections.Counter(x["outcome"] for x in E)
        print(f"[{sname}] {k:22s} SR {C['ok'] / a.n:.2f} {dict(C)}", flush=True)
    sr = float(np.mean([x["success"] for x in eps]))
    out["sets"][sname] = dict(episodes=eps, sr=sr, sec=round(time.time() - t0))
    print(f"[{sname}] ALL SR {sr:.3f}  ({time.time() - t0:.0f}s)", flush=True)
json.dump(out, open(os.path.join(a.out, "eval2d.json" if a.policy != "pid" else "eval2d_pid.json"), "w"), indent=0)
