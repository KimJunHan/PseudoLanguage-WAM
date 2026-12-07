"""두 갈래(다봉) 행동 진단: 공사·폐쇄 진입 직전 상태를 복제해 갈래별로 끝까지 굴려 비교.
  det  = 정책 평균 행동 (평가 방식)         sto  = 확률 정책 (5 회 평균)
  go   = 지금 진입 (오프셋 최대로 4 s 고정, 이후 정책)
  wait = 기다렸다 진입 (대향차가 앞 120 m 에서 빠질 때까지 오프셋 0 고정, 최대 40 s, 이후 정책)
go·wait 가 둘 다 det 보다 나으면 → 가우시안 평균이 두 모드 사이로 뭉개짐 (다봉 정책 필요 근거).
또 det 주행에서 오프셋이 차로 사이(0.3–0.7·LW)에 걸친 시간 비율 = "어정쩡" 지표.
    python3 rl/diag_modes.py [variants...]"""
import copy, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stable_baselines3 import PPO
from scenario_env import ScenarioEnv, LW

VARS = sys.argv[1:] or ["ppo+occl+rlag", "ppo+rlag", "ppo"]
KINDS = ["construction", "construction_closure"]; N = 30; R = os.path.dirname(os.path.abspath(__file__))


def mk(v):
    kw = dict(occl="occl" in v)
    if "rlag" in v: kw.update(cost_v="rss", cost_scale={"construction": 0.1, "construction_closure": 0.1})
    return ScenarioEnv(mode="residual", reward_v=6, **kw)


def run(env, obs, m, mode, det=True, max_t=None):
    """mode: None=정책, 'go', 'wait'. 끝나면 (success, collided, cost, straddle 비율)."""
    t0 = env.t; strad = n = 0; info = None
    while True:
        a, _ = m.predict(obs, deterministic=det); a = np.array(a, float)
        if mode == "go" and env.t - t0 < 4.0 and env.y < 2.5: a[0] = 1.0
        if mode == "wait":
            onc = [b for b in env.objs if b.role == "oncoming"]
            if env.t - t0 < 40.0 and any(-10 < b.x - env.x < 120 for b in onc): a[0] = -1.0
            else: mode = None
        obs, r, te, tr, info = env.step(a); n += 1; strad += 0.3 * LW < env.y_ref < 0.7 * LW
        if te or tr: return info["success"], info["collided"], info["cost"], strad / max(n, 1)


out = {}
for v in VARS:
    for s in range(3):
        p = os.path.join(R, "runs_v6", f"{v}_s{s}", "model.zip")
        if not os.path.exists(p): continue
        m = PPO.load(p, device="cpu"); env = mk(v)
        for k in KINDS:
            res = {b: [] for b in ("det", "sto", "go", "wait")}; strad = []
            for e in range(N):
                obs, _ = env.reset(seed=100000 + e, options={"kind": k})
                snap = None
                while True:   # 결정 지점: 가장 가까운 콘이 30 m 안, 아직 내 차로
                    cg = min(b.x for b in env.objs if b.role == "cone") - env.x
                    if cg < 30 and env.y < 1.0: snap = (copy.deepcopy(env), obs.copy()); break
                    a, _ = m.predict(obs, deterministic=True); obs, r, te, tr, info = env.step(a)
                    if te or tr: break
                if snap is None: continue
                for b in ("det", "go", "wait"):
                    E, o = copy.deepcopy(snap[0]), snap[1].copy(); r_ = run(E, o, m, None if b == "det" else b); res[b].append(r_[:3])
                    if b == "det": strad.append(r_[3])
                for _ in range(5):
                    E, o = copy.deepcopy(snap[0]), snap[1].copy(); res["sto"].append(run(E, o, m, None, det=False)[:3])
            if not res["det"]: continue   # 결정 지점이 없음 (정책이 30 m 전에 이미 옆으로 붙음)
            row = {b: dict(sr=float(np.mean([x[0] for x in L])), coll=float(np.mean([x[1] for x in L])), cost=float(np.mean([x[2] for x in L]))) for b, L in res.items() if L}
            row["straddle"] = float(np.mean(strad)) if strad else None; row["n"] = len(res["det"])
            out[f"{v}_s{s}/{k}"] = row; json.dump(out, open(os.path.join(R, "runs_v6", "diag_modes.json"), "w"), indent=1)   # 중간 저장
            print(f"{v:16s} s{s} {k:21s} n{row['n']:3d} " + "  ".join(f"{b} {row[b]['sr']*100:3.0f}%/c{row[b]['coll']*100:2.0f}%/cost{row[b]['cost']:5.1f}" for b in ("det", "sto", "go", "wait")) + f"  straddle {row['straddle']:.2f}", flush=True)
json.dump(out, open(os.path.join(R, "runs_v6", "diag_modes.json"), "w"), indent=1)
