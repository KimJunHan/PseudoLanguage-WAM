"""공사 시나리오: 손으로 짠 우회(대향차 틈 기다렸다 가기)가 lag cost 예산(2)을 지킬 수 있는지 — 예산이 실현 가능한지 확인.
cost = TTC<1.5 s 스텝 + 5·충돌. 원인별로: 대향차 TTC 인지, 대향차가 양보(감속) 중일 때인지."""
import sys, numpy as np
sys.path.insert(0, "/workspace/sv/rl")
from scenario_env import ScenarioEnv
CV = sys.argv[1] if len(sys.argv) > 1 else "ttc"; TL = float(sys.argv[2]) if len(sys.argv) > 2 else 60.0
for wait_m in (45, 80, 120):
    env = ScenarioEnv(mode="residual", reward_v=6, cost_v=CV); env.t_limit = TL
    for k in ("construction", "construction_closure"):
        C, S, Y = [], [], []
        for s in range(30):
            o, _ = env.reset(seed=100000 + s, options={"kind": k}); done = False; ylds = 0
            while not done:
                cones = [b for b in env.objs if b.role == "cone"]; onc = [b for b in env.objs if b.role == "oncoming"]
                near = any(-8 < c.x - env.x < 40 for c in cones); end = max(c.x for c in cones)
                clear = all(not (-10 < b.x - env.x < wait_m) for b in onc)
                off = 1.0 if (near and (clear or env.y > 1.5)) or (env.x < end + 6 and env.y > 1.5) else 0.0
                cg = min(c.x for c in cones) - env.x
                acc = (-1.0 if cg < 22 else 0.0) if (near and not clear and env.y < 1.0) else 0.0      # 콘 12 m 이상 앞에서 대기 (너무 붙으면 정지 상태에서 차로 변경 불가)
                if off > 0 and env.y < 2.5: acc = max(acc, 0.4)                                              # 출발: 기본 제어기의 콘 앞 제동을 이김
                c0 = env.cost
                o, r, te, tr, info = env.step(np.array([off, 0.0, acc])); done = te or tr
                if env.cost > c0 and any(b.role == "oncoming" and b.v < getattr(b, "v_go", b.v) - 0.5 for b in onc): ylds += 1
            C.append(info["cost"]); S.append(info["success"]); Y.append(ylds)
        print(f"wait {wait_m:3d} m {k:22s} SR {np.mean(S):.2f}  cost mean {np.mean(C):5.2f} median {np.median(C):5.2f}  ≤2: {np.mean(np.array(C) <= 2):.2f}  cost-steps while oncoming yielding {np.mean(Y):.1f}")
