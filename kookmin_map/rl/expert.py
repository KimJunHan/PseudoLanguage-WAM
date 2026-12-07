"""규칙 기반 행동 계획 전문가 (공사·차로 폐쇄): 감지 결과만 사용 (env._detect, 0.3 s 지연 없는 현재 감지).
  - 필요 횡위치: 앞 콘/작업자를 이격 기준(콘 0.5, 작업자 1.5 m) + 여유로 피하는 ego 중심 y
  - 틈 판단: 대향 차로를 써야 하면, 통과 구간(콘 끝 + 6 m)을 마칠 시간 T 동안 대향차가 그 구간에 들어오지 않을 때만 진입.
    대향차가 양보해 멈춰 있고 통과 폭(_corridor)이 있으면 진입. 진입 후에는 끝까지 간다(되돌아오면 교착).
  - 대기: 첫 콘 앞 12 m 정지 (기본 제어기의 콘 제동 + 잔차 감속)
행동 = env v6 행동 (목표 오프셋/LW, 조향 보정, 가속 보정/4).  python3 rl/expert.py [n]  → 2D 성공률"""
import sys, os, math, copy, collections, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scenario_env import ScenarioEnv, KINDS_V3, LW, EGO_W, EGO_L, DT

C_CONE, C_WORK, V_PASS = 0.75, 1.75, 6.0


def overlap(o, y, m):
    return abs(o.y - y) < o.w / 2 + EGO_W / 2 + m


class Expert:
    """규칙 기반 행동 계획 (특권 정보 없음: env._detect 결과만).
    콘은 10 m 안에서만 보임(DET) → 본 콘·작업자를 기억해 필요 횡위치 tgt 계산, 대향 차로를 써야 하면
    45 m 안에 다가오는 대향차가 없을 때 진입(45 m 밖 대향차는 정지 가능). 진입 후엔 기억한 장애물 끝까지 유지.
    제어: 조향 = 목표 횡위치 강한 추종, 속도 = 계획 횡구간(현재 y ~ tgt)에 걸치는 물체 앞 2 m 정지 곡선 (기본 제어기 제동을 덮지 않음).
    출력은 env v6 잔차 행동으로 변환."""
    def __init__(self): self.reset()

    def reset(self): self.committed = False; self.mem = {}; self.trk = {}

    def plan(self, env):
        det = env._detect(); x, y = env.x, env.y
        for o in det:
            if o.cls == "cone" or o.role == "worker": self.mem[getattr(o, "uid", id(o))] = o      # perc: 잡음 사본 → 원본 id 로 기억 (최신 관측으로 갱신)
        obst = [o for o in self.mem.values() if o.x + o.l / 2 > x - EGO_L / 2 - 0.5]
        if not obst:
            self.committed = False; return 0.0, None, det
        y_need = max(o.y + o.w / 2 + (C_WORK if o.role == "worker" else C_CONE) + EGO_W / 2 for o in obst)
        tgt = float(np.clip(y_need, 0.0, LW))
        if tgt + EGO_W / 2 > LW / 2 + 0.05 and not self.committed:
            # 틈 판단 (2026-12-03): 기억한 장애물 끝 + 6 m 까지 빠져나갈 시간 T_ego 동안 그 지점에 닿는 대향차가 없을 때만 진입.
            #   예전 '앞 60 m 안 대향차 없음' 은 폐쇄 구간(≈ 60 m)을 5–6 m/s 로 지나는 10 s 남짓을 못 봐서, 90 m 밖 트럭과 대향 차로에서 마주 서 교착(dense 시간 초과의 주원인)
            x_end = max(o.x + o.l / 2 for o in obst) + 6.0 + EGO_L / 2
            t_ego = (x_end - x) / V_PASS + 2.0 + max(0.0, V_PASS - env.v) / 2.0
            blocked = False
            for o in det + [t_[0] for t_ in self.trk.values()]:
                if o.role != "oncoming" or o.x + o.l / 2 < x - EGO_L / 2: continue
                if o.v > 0.5: blocked |= (o.x - o.l / 2 - x_end) / o.v < t_ego          # 움직이는 대향차가 내가 빠져나가기 전에 구간 끝에 옴
                else: blocked |= o.x - o.l / 2 < x_end + 3.0                          # 구간 안·바로 앞에 서 있는 대향차
            if blocked: return min(tgt, LW / 2 - EGO_W / 2 - 0.1), obst, det     # 내 차로 안에서 최대한 비켜 대기
            self.committed = True
        return tgt, obst, det

    def __call__(self, env):
        tgt, obst, det = self.plan(env); x, y, v, h = env.x, env.y, env.v, env.h
        # 추적 기억: 인지가 잠깐 놓친 물체(누락은 시간적으로 이어짐)를 1 s 동안 등속 예측으로 유지 → 비켜 서는 대향차에 다가가 부딪히는 것 방지
        for o in det: self.trk[getattr(o, "uid", id(o))] = (o, env.t)
        seen = {getattr(o, "uid", id(o)) for o in det}; held = []
        for k_, (o, t0) in list(self.trk.items()):
            if k_ in seen: continue
            if env.t - t0 > 1.0: del self.trk[k_]; continue
            c = copy.copy(o); dt_ = env.t - t0; c.x += o.v * math.cos(o.h) * dt_; c.y += o.v * math.sin(o.h) * dt_; held.append(c)
        det = det + held
        ylo, yhi = min(y, tgt), max(y, tgt)
        v_des = env.v_cruise if obst is None else (V_PASS if abs(y - tgt) < 0.35 else 3.0)
        for o in det:
            dx = o.x - x
            if dx < 0: continue
            if o.role == "oncoming": dx += -o.v * 1.5
            if any(overlap(o, yy, 0.45 if o.role == "oncoming" else 0.35) for yy in (ylo, (ylo + yhi) / 2, yhi)):
                v_des = min(v_des, math.sqrt(max(0.0, 2 * 3.0 * (dx - EGO_L / 2 - o.l / 2 - 2.0))))
        acc = float(np.clip(1.5 * (v_des - v), -8.0, 2.0))
        st = float(np.clip(-(0.35 * (y - tgt) + 1.4 * h), -0.5, 0.5))
        ub = env._base_now()
        return np.array([tgt / LW, np.clip((st - ub[0]) / 0.25, -1, 1), np.clip((acc - ub[1]) / 4.0, -1, 1)])


def occl_cap(env, a, st=None, t_r=0.5, a_brk=4.0, v_min=2.5, ref="front", creep=2.0):
    """가림 속도 제한 + 서행 진입 (Autoware behavior_velocity occlusion_spot 과 같은 생각).
    - 갓길 주차 차량(가림 물체)의 기준점(ref: rear = 뒤 끝, 자전거는 뒤쪽에서 나옴)에서 무엇이 나와도 반응 t_r 후 a_brk 로
      그 지점 앞에 설 수 있는 속도로 제한, 가림 구간 안은 v_min. 잔차 가속만 줄인다(정책의 감속은 그대로).
    - 서행 진입: 가림 물체 근처에서 creep s 이상 서 있고 앞 8 m 경로에 감지된 물체가 없으면 1.5 m/s 까지 천천히 진입
      (보이지 않는 위험을 기다리며 무한 정지하는 교착 방지)."""
    v_cap = 99.0; near = False
    for o in env._detect():
        if not (o.cls == "car" and o.occluder and o.role != "oncoming") or o.y > 0.0: continue
        pt = (o.x - o.l / 2 if ref == "rear" else o.x + o.l / 2) - env.x - EGO_L / 2
        if o.x + o.l / 2 - env.x + EGO_L / 2 < -1.0 or pt > 40.0: continue
        near = near or pt < 12.0
        d = max(0.0, pt - 1.0)
        v_cap = min(v_cap, max(v_min, -a_brk * t_r + math.sqrt((a_brk * t_r) ** 2 + 2 * a_brk * d)))
    a = np.array(a, dtype=float); ub = env._base_now(); acc_now = ub[1] + 4.0 * float(a[2])
    if v_cap < 99.0:
        acc_cap = float(np.clip(1.5 * (v_cap - env.v), -6.0, 3.0))
        if acc_now > acc_cap: a[2] = float(np.clip((acc_cap - ub[1]) / 4.0, -1, 1)); acc_now = acc_cap
    if st is not None:
        st["stop"] = st.get("stop", 0.0) + DT if env.v < 1.0 else 0.0              # 0.3–0.5 m/s 로 기어가는 것도 정지로 봄
        if near and st["stop"] > creep:
            clear = not any(0 < o.x - env.x < 8.0 + EGO_L and overlap(o, env.y, 0.3) for o in env._detect() if not (o.cls == "car" and o.occluder and o.role != "oncoming"))
            if clear and env.v < 2.0: a[2] = float(np.clip((max(acc_now, 1.0) - ub[1]) / 4.0, -1, 1))
    return a


def lat_guard(env, a, m_park=0.3, m_onc=0.4, t_onc=4.0):
    """측면 가드 (2026-12-03, dense 주차 줄 실패 진단): RL 잔차가 차를 (1) 갓길 주차 차량 쪽으로, (2) 다가오는 대향차 쪽으로 미는 것만 막는다.
    0.5 s 뒤 예측 횡위치 y_p 가 허용 구간 [y_min, y_max] 밖으로 나가려 하면 조향 잔차(a1)를 안쪽으로 고정하고, 목표 오프셋(a0)은 y_max 로 제한.
      y_min = 앞 −L…20 m 안 주차 차량 안쪽 끝 + ego 반폭 + m_park,  y_max = t_onc s 안에 만날 대향차 바깥 끝 − ego 반폭 − m_onc"""
    a = np.array(a, dtype=float); det = env._detect(); y_min, y_max = -9.0, 9.0
    for o in det:
        dx = o.x - env.x
        if o.cls == "car" and o.occluder and o.role != "oncoming" and o.y < 0 and -EGO_L < dx < 20.0:
            y_min = max(y_min, o.y + o.w / 2 + EGO_W / 2 + m_park)
        if o.role == "oncoming" and dx > -EGO_L:
            gap = dx - (o.l + EGO_L) / 2
            if gap / max(env.v + max(o.v, 0.0), 0.5) < t_onc: y_max = min(y_max, o.y - o.w / 2 - EGO_W / 2 - m_onc)
    if y_min > y_max: return a                                                 # 둘 다 지킬 수 없으면 정책·속도 제한에 맡김
    y_p = env.y + env.v * math.sin(env.h) * 0.5
    if y_p < y_min + 0.1: a[1] = max(a[1], float(np.clip(2.0 * (y_min + 0.1 - y_p), 0.0, 1.0)))
    if y_p > y_max - 0.1:
        a[1] = min(a[1], -float(np.clip(2.0 * (y_p - y_max + 0.1), 0.0, 1.0))); a[0] = min(a[0], max(0.0, y_max) / LW)
    return a


class Hybrid:
    """하이브리드: 공사 구역(콘·작업자를 본 적 있고 아직 안 지남)은 규칙 기반 계획기, 그 밖은 강화학습 잔차 정책."""
    def __init__(self, model, cap=None, guard=True): self.model = model; self.ex = Expert(); self.mode = "rl"; self.cap = cap; self.guard = guard   # guard: lat_guard (cap 이 켜졌을 때만)   # cap: occl_cap 인자 (None = 끔)

    def reset(self): self.ex.reset(); self.mode = "rl"; self.st = {}

    def __call__(self, env, obs):
        a_ex = self.ex(env)                                                   # 기억 갱신은 매 스텝
        zone = any(o.x + o.l / 2 > env.x - EGO_L / 2 - 0.5 for o in self.ex.mem.values())
        self.mode = "rule" if zone else "rl"
        if zone: return a_ex
        a = self.model.predict(obs, deterministic=True)[0]
        if self.cap is None: return a
        a = occl_cap(env, a, self.st, **self.cap)
        return lat_guard(env, a) if self.guard else a


def run(kind, seed, road=True, expert=None, model=None, kw=None):
    e = ScenarioEnv(kinds=[kind], reward_v=6, road=road, **(kw or {})); o, _ = e.reset(seed=seed, options={"kind": kind}); d = False
    ex = expert or Expert(); ex.reset()
    while not d:
        a = (ex(e, o) if isinstance(ex, Hybrid) else ex(e)) if model is None else model.predict(o, deterministic=True)[0]
        o, r, t, tr, i = e.step(a); d = t or tr
    c = "ok" if i["success"] else ("coll" if e.collided else ("timeout" if tr else ("offroad" if e.x <= e.goal_x else "criteria")))
    return c, e


if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    for k in ("construction", "construction_closure"):
        C = collections.Counter(); crit = []
        for s in range(N):
            c, e = run(k, 10000 + s); C[c] += 1
            if c == "criteria": crit.append((round(e.min_cone_lat, 2), round(e.min_worker, 2)))
        print(f"{k:22s} " + " ".join(f"{a}:{C[a]}" for a in ("ok", "coll", "timeout", "criteria", "offroad")), crit[:5], flush=True)
