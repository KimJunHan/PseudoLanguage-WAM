"""잔차 RL 알고리즘 비교: SAC 잔차 / PPO 잔차 / α-RPO(PPO) — rl/scenario_env.py 의 국민대 시나리오 7종에서 학습·평가.
  python3 rl/train_compare.py --algo sac|ppo|arpo --seed 0 --steps 300000      → rl/runs/<algo>_s<seed>/{model.zip, eval.json}
  python3 rl/train_compare.py --algo base                                          → 기준선(모델+PID) 평가만
α-RPO: u = (1−α)·u_base + π(s), α 를 학습 처음 25% 동안 0 → 1 선형 (Trumpp et al. 2026). 원 논문의 "동기화 트릭"(α 갱신을
PPO 중요도 비율에 반영)은 생략하고 α 를 환경 쪽에 둠 → 간이 구현."""
import argparse, json, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scenario_env import ScenarioEnv, KINDS, KINDS_V3, POP
from stable_baselines3 import SAC, PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv

ap = argparse.ArgumentParser(); ap.add_argument("--algo", required=True); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--steps", type=int, default=300000); ap.add_argument("--reward_v", type=int, default=2); ap.add_argument("--eval_eps", type=int, default=50); ap.add_argument("--eval_only", action="store_true")
ap.add_argument("--mods", default="", help="PPO 기여 모듈 쉼표 목록: occl(가림 인지 관측), lag(제약 PPO 라그랑주), klag(시나리오별 라그랑주 승수), rlag(lag + RSS 대향차 cost + 기준 정책 정규화 예산), gate(개입 게이트), cur(실패 기반 커리큘럼), post(진입 이후 통과 폭 관측 + 교착 벌점)")
ap.add_argument("--init", default="", help="이어 학습: runs_v<rv>/<폴더> 의 모델·λ 에서 시작 (mods 에 ft 를 넣어 폴더 구분)")
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--cost_budget", type=float, default=2.0, help="lag: 에피소드당 허용 cost (TTC<1.5 s 스텝 수 + 충돌 5)"); a = ap.parse_args()
MODS = set(filter(None, a.mods.split(","))); EKW = dict(occl="occl" in MODS, gate="gate" in MODS)
if "perc" in MODS: EKW["perc"] = True   # HiP-AD 형 인지 오차 (지연·누락·거리 오차)
if "road" in MODS: EKW["road"] = True   # 차로 끝 = 연석 (캠퍼스 도로)
if "dr" in MODS: EKW["dr"] = True       # 조향 이득·지연 무작위화
if "dense" in MODS: EKW["dense"] = 0.7  # 판정 대상 물체 추가 시나리오 70 % + 기본 30 % (2026-12-02)
if "post" in MODS: EKW["post"] = True   # 진입 이후: 통과 폭·양보 관측 + 교착 벌점
if "rlag" in MODS:   # 기준 정책 정규화 예산: 대향차 위험은 RSS 로, 공사·폐쇄 cost 는 ×2/20 (rl/_scripted_cost.py 기준 운전 RSS cost ≈ 20)
    EKW.update(cost_v="rss", cost_scale={"construction": 0.1, "construction_closure": 0.1})
torch.set_num_threads(2)  # PPO·SAC MLP 는 CPU 가 충분, GPU 는 HiP-AD 실험용으로 비움 (2026-11-30 RL 15 개가 GPU 10.6 GB 차지해 OOM)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs" if a.reward_v == 1 else f"runs_v{a.reward_v}", a.algo + "".join("+" + m for m in sorted(MODS)) + f"_s{a.seed}"); os.makedirs(out, exist_ok=True)
mode = {"sac": "residual", "ppo": "residual", "arpo": "arpo", "base": "base"}[a.algo]


class Contrib(BaseCallback):
    """lag: 롤아웃마다 λ ← clip(λ + 0.05·(평균 에피소드 cost − 예산), 0, 5) (PPO-Lagrangian 이중 상승).
    cur: 시나리오별 성공률 EMA → 추첨 가중치 0.3 + (1 − SR) (실패 많은 시나리오를 더 자주)."""
    def __init__(self, kinds):
        super().__init__(); self.lam = 0.0; self.costs = []; self.sr = {k: 0.5 for k in kinds}; self.kinds = kinds; self.log = []
        # klag: 시나리오마다 λ_k 를 따로 이중 상승 — 단일 λ 는 본질적으로 cost 가 큰 시나리오(공사: 대향차 TTC)가 전체 λ 를 끌어올려
        #       다른 시나리오까지 과보수화 하거나, 반대로 그 시나리오를 "포기" 하게 만듦 (lag: 공사 SR 30 → 0 %)
        self.lam_k = {k: 0.0 for k in kinds}; self.costs_k = {k: [] for k in kinds}
    def _on_step(self):
        for inf in self.locals["infos"]:
            if "cost" in inf:
                self.costs.append(inf.get("cost_n", inf["cost"])); k = inf["kind"]; self.costs_k[k].append(inf["cost"]); self.sr[k] = 0.95 * self.sr[k] + 0.05 * float(inf["success"])
        return True
    def _on_rollout_end(self):
        if ("lag" in MODS or "rlag" in MODS) and self.costs:
            self.lam = float(np.clip(self.lam + 0.05 * (np.mean(self.costs) - a.cost_budget), 0.0, 5.0)); self.training_env.env_method("set_param", "lag_lambda", self.lam)
        if "klag" in MODS:
            for k, c in self.costs_k.items():
                if c: self.lam_k[k] = float(np.clip(self.lam_k[k] + 0.05 * (np.mean(c) - a.cost_budget), 0.0, 5.0))
            self.training_env.env_method("set_param", "lag_k", dict(self.lam_k))
        if "cur" in MODS: self.training_env.env_method("set_param", "kind_w", [0.3 + (1 - self.sr[k]) for k in self.kinds])
        self.log.append(dict(t=self.num_timesteps, lam=self.lam, lam_k={k: round(v, 3) for k, v in self.lam_k.items()}, cost=float(np.mean(self.costs)) if self.costs else None, sr={k: round(v, 3) for k, v in self.sr.items()}))
        self.costs = []; self.costs_k = {k: [] for k in self.kinds}


class Alpha(BaseCallback):
    def __init__(self, total): super().__init__(); self.total = total
    def _on_step(self):
        al = min(1.0, self.num_timesteps / (0.25 * self.total)); self.training_env.env_method("set_param", "alpha", al); return True


model = None; t0 = time.time()
if a.eval_only:
    model = (SAC if a.algo == "sac" else PPO).load(os.path.join(out, "model"))
elif a.algo == "sac":
    env = ScenarioEnv(mode=mode, seed=a.seed, reward_v=a.reward_v)
    model = SAC("MlpPolicy", env, seed=a.seed, device="cpu", learning_rate=3e-4, buffer_size=300000, batch_size=256, gamma=0.99, tau=0.005,
                learning_starts=5000, policy_kwargs=dict(net_arch=[256, 256]), verbose=0)
    model.learn(a.steps)
elif a.algo in ("ppo", "arpo"):
    venv = make_vec_env(lambda: ScenarioEnv(mode=mode, reward_v=a.reward_v, **EKW), n_envs=8, seed=a.seed, vec_env_cls=DummyVecEnv)
    model = PPO("MlpPolicy", venv, seed=a.seed, device="cpu", n_steps=1024, batch_size=256, n_epochs=10, gamma=0.99, gae_lambda=0.95, clip_range=0.2,
                ent_coef=0.0, learning_rate=a.lr, policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])), verbose=0)
    cb = Contrib(venv.get_attr("kinds")[0]) if MODS else None
    if a.init:
        src = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"runs_v{a.reward_v}", a.init)
        model = PPO.load(os.path.join(src, "model"), env=venv, device="cpu", learning_rate=a.lr, seed=a.seed)
        if cb and os.path.exists(os.path.join(src, "train_log.json")):
            cb.lam = json.load(open(os.path.join(src, "train_log.json")))[-1]["lam"]; venv.env_method("set_param", "lag_lambda", cb.lam)
    model.learn(a.steps, callback=Alpha(a.steps) if a.algo == "arpo" else cb)
    if cb: json.dump(cb.log, open(os.path.join(out, "train_log.json"), "w"))
train_s = time.time() - t0
if model is not None and not a.eval_only: model.save(os.path.join(out, "model"))
# 평가: 종류마다 같은 seed 로 eval_eps 번, 결정적 행동, α-RPO 는 α=1 (정책 단독)
env = ScenarioEnv(mode=mode, alpha=1.0 if a.algo == "arpo" else 0.0, reward_v=a.reward_v, **EKW); res = {}
EK = env.kinds
for k in EK:
    R = []
    for s in range(a.eval_eps):
        o, _ = env.reset(seed=100000 + s, options={"kind": k}); done = False
        while not done:
            act = model.predict(o, deterministic=True)[0] if model is not None else np.zeros(env.action_space.shape)
            o, r, te, tr, info = env.step(act); done = te or tr
        R.append(info)
    ev = [i for i in R if i["avoidable"] or k not in POP]
    res[k] = dict(n=len(ev), sr=float(np.mean([i["success"] for i in ev])) if ev else 0.0, coll=float(np.mean([i["collided"] for i in R])),
                  passed=float(np.mean([i["passed"] for i in R])), min_ttc=float(np.median([i["min_ttc"] for i in R])),
                  res_rms=float(np.mean([i["res_rms"] for i in R])), jerk=float(np.mean([i["jerk_rms"] for i in R])), time=float(np.mean([i["time"] for i in R])),
                  cost=float(np.mean([i.get("cost", 0) for i in R])), gate_on=float(np.mean([i.get("gate_on", 1) for i in R])))
res["_all"] = dict(sr=float(np.mean([res[k]["sr"] for k in EK])), coll=float(np.mean([res[k]["coll"] for k in EK])), train_s=train_s,
                  cost=float(np.mean([res[k]["cost"] for k in EK])), gate_on=float(np.mean([res[k]["gate_on"] for k in EK])))
json.dump(res, open(os.path.join(out, "eval.json"), "w"), indent=1)
print(a.algo, a.seed, "SR %.2f coll %.2f" % (res["_all"]["sr"], res["_all"]["coll"]), "train %.0f s" % train_s)
