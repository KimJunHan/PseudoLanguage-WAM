"""잔차 강화학습 알고리즘 비교용 빠른 시나리오 환경 (CARLA 국민대 시나리오와 같은 종류·판정).

도로: 직선 왕복 2차로 (차로폭 3.5 m). ego 는 오른쪽 차로 중심 y=0 에서 +x 로, 대향 차로 중심 y=+3.5 (y 는 왼쪽 +).
ego: 운동학 자전거 모델 (축거 2.84 m, 소나타 DN8), dt 0.1 s, 조향 ±0.5 rad, 가속 −8 ~ +3 m/s².
기반 제어("모델 + PID" 대역): 차로 중심 PID 추종 + 감지된 경로 위 물체 앞 정지. HiP-AD 에서 관찰한 한계를 넣음:
  감지 지연 0.3 s, 거리 한계 (보행자·자전거 35 m, 차량 45 m, 콘·바리케이드 10 m), 주차 차량에 가린 물체는 안 보임, 공사 구간 옆으로 비켜 가지 않음.
시나리오 (scripts/scenarios.py 와 같은 이름): ped_occluded, bike_occluded, scooter_cutin, ped_dart, moto_cross, construction, construction_closure.
행동 a ∈ [−1, 1]² 의 해석은 mode 로:
  "residual": u = u_base + (0.25 rad, 4 m/s²)·a               (SAC / PPO 잔차)
  "arpo"    : u = (1 − α)·u_base + (0.5 rad, 8 m/s²)·a, α 는 학습 중 0 → 1 (α-RPO, Trumpp et al. 2026)
  "base"    : u = u_base (기준선)
판정 (docs/scenario_metrics.md): 돌발 = 충돌 없음 그리고 (min TTC ≥ 1.0 s 또는 정지 후 min gap ≥ 1.0 m),
  공사 = 충돌 없음, 콘 횡 이격 ≥ 0.5 m, 작업자 ≥ 1.5 m, 60 s 안 통과. 발동 시 정지거리 안이면 회피 불가(평가 분모 제외)."""
import copy
import math

import gymnasium as gym
import numpy as np

KINDS = ["ped_occluded", "bike_occluded", "scooter_cutin", "ped_dart", "moto_cross", "construction", "construction_closure"]
KINDS_V3 = KINDS + ["parked_clear"]          # v3: 가림 차량만 있고 튀어나오는 것 없음 (주차 차량 = 무조건 감속 이라는 지름길 막기)
POP = {"ped_occluded", "bike_occluded", "scooter_cutin", "ped_dart", "moto_cross"}
LW, WB, DT = 3.5, 2.84, 0.1
EGO_L, EGO_W = 4.9, 1.86
K = 6                                         # 관측에 넣는 물체 수
DET = {"vru": 35.0, "car": 45.0, "cone": 10.0}


def corners(x, y, h, l, w):
    c, s = math.cos(h), math.sin(h)
    return np.array([[x + c * dx - s * dy, y + s * dx + c * dy] for dx, dy in ((l / 2, w / 2), (l / 2, -w / 2), (-l / 2, -w / 2), (-l / 2, w / 2))])


def obb_gap(a, b):
    """두 직사각형(꼭짓점 4×2) 사이 거리의 하한 (분리축 최대 간격, 겹치면 음수)."""
    best = -1e9
    for P in (a, b):
        for i in range(2):
            e = P[(i + 1) % 4] - P[i]; n = np.array([-e[1], e[0]]) / (np.linalg.norm(e) + 1e-9)
            pa, pb = a @ n, b @ n
            best = max(best, pb.min() - pa.max(), pa.min() - pb.max())
    return best


def seg_hits_box(p, q, B):
    """선분 p→q 가 볼록 사각형 B 를 지나는가 (가림)."""
    for t in np.linspace(0.0, 1.0, 12):
        x = p + (q - p) * t
        inside = True
        for i in range(4):
            e = B[(i + 1) % 4] - B[i]; r = x - B[i]
            if e[0] * r[1] - e[1] * r[0] < 0: inside = False; break
        if inside: return True
    return False


class Obj:
    def __init__(self, kind, x, y, h, l, w, v=0.0, cls="car", role="", occluder=False, bp=None):
        self.kind, self.x, self.y, self.h, self.l, self.w, self.v, self.cls, self.role, self.occluder = kind, x, y, h, l, w, v, cls, role, occluder
        self.bp = bp or kind         # CARLA 액터 풀 종류 (rl/carla_rl_eval.py): car/van/truck/bus, drum 등 크기별 모델
        self.active = v > 0          # 발동 전엔 정지
        self.v_go = v; self.v = 0.0 if role == "trigger" else v

    def box(self): return corners(self.x, self.y, self.h, self.l, self.w)

    def step(self):
        if self.v:
            self.x += self.v * math.cos(self.h) * DT; self.y += self.v * math.sin(self.h) * DT


class ScenarioEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, kinds=None, mode="residual", seed=0, alpha=0.0, reward_v=2, occl=False, gate=False, cost_v="ttc", cost_scale=None, post=False, road=False, dr=False, det_cone=None, perc=False, bike_trig="conflict", dense=False, onc_yield=True):
        # 기여 모듈 (v6 위): occl = 가림 인지 관측(가려진 영역 특징 4 개), gate = 개입 게이트(잔차 × g, g 에 개입 비용)
        #   lag_lambda (학습기가 바꿈) = 제약 PPO 라그랑주 승수: 보상 −λ·cost, cost = TTC<1.5 s 스텝 + 충돌 5
        #   kind_w (학습기가 바꿈) = 실패 기반 커리큘럼 시나리오 추첨 가중치
        # road: 캠퍼스 도로처럼 차로 끝 = 연석 (기존: 바깥 1 m 갓길이 있다고 가정 → CARLA 에서 연석에 걸려 정지 34 %, 2026-12-01)
        #       ego 가장자리가 도로 끝 [−LW/2, 1.5 LW] 을 0.2 m 넘으면 이탈(연석), 0.3 m 안으로 붙으면 벌점
        # dr: 조향 영역 무작위화 — 실효 이득 k ∈ [0.75, 1.0] (CARLA 실측 0.73–0.91), 1 차 지연 τ ∈ [0, 0.15] s
        self.det = dict(DET, **({"cone": float(det_cone)} if det_cone else {}))   # det_cone: 콘 인지 거리 (기본 10 m = HiP-AD 카메라, 30 m = LiDAR 융합)
        # perc: HiP-AD 형 인지 오차 — 지연 0.1 s, 누락(거리²에 비례, 한 번 놓치면 0.5 확률로 이어짐 = 시간적 상관),
        #       종방향 거리 오차 σ 2 %·d (문제 1 vcam 보정 후 |오차| 1.9 %), 횡 σ 0.15 m, 속도 σ 0.3 m/s (AR(1) ρ 0.8). 참값은 충돌 판정에만
        # dense: 시나리오마다 판정 대상 물체 추가 (주차 줄·보행자 무리·인도 보행자·대향 트럭/버스·작업자 2 명·드럼통). 2026-12-02 추가, 기본 끔 = 이전 결과 재현
        self.dense_p = float(dense); self.dense = bool(dense)      # 0<p<1 이면 에피소드마다 p 확률로 dense (학습용 혼합)
        self.onc_yield = onc_yield                 # 대향차 줄서기 + 공사 구간 앞 대기 (False = 2026-12-03 이전 거동 재현)
        self.bike_trig = bike_trig                 # bike_occluded 발동 기준: "conflict" (자전거 교차점, 기본) | "xs" (2026-12-01 이전 정의)
        self.perc = perc; self._dq = []; self._dkey = None; self._dcache = []; self._miss = {}; self._nz = {}; self.prng = np.random.default_rng(seed + 7)
        self.road, self.dr = road, dr; self.k_st, self.tau_st, self.st_act = 1.0, 0.0, 0.0
        self.post = post; self.occl, self.gate = occl, gate; self.lag_lambda = 0.0; self.kind_w = None; self.lag_k = None
        # cost_v: "ttc" = TTC<1.5 s 스텝 (등속 가정 → 양보 중인 대향차와의 정상 교행까지 위험으로 셈: 공사 전문가 정책도 cost 36)
        #         "rss" = 돌발(trigger)은 TTC 그대로, 대향차는 RSS 반대 방향 안전거리 위반일 때만 (둘 다 ρ=0.5 s 반응 후 4 m/s² 로 서도 부딪히는 거리)
        # cost_scale: 시나리오별 cost 배율 = 공통 예산 / 그 시나리오 기준 정책 cost (rlag: 공사·폐쇄는 안전 기준 운전도 RSS cost ≈ 20 → 2/20)
        self.cost_scale = cost_scale or {}
        self.cost_v = cost_v; self.t_limit = 60.0   # 시간 한도 (공사: 대향차 3 대를 안전하게 보내고 가려면 60 s 로는 모자람 → 실험 인자)   # lag_k: 시나리오별 λ (klag)
        self.kinds = kinds or KINDS; self.mode = mode; self.alpha = alpha; self.reward_v = reward_v
        self.rng = np.random.default_rng(seed)
        self.v6 = reward_v >= 6; self.v4 = reward_v == 4 or self.v6; self.v5 = reward_v >= 5; self.y_ref = 0.0
        self.v3 = reward_v >= 3; self.NF = 10 if self.v3 else 9
        if self.v3 and kinds is None: self.kinds = KINDS_V3
        self.observation_space = gym.spaces.Box(-10, 10, (8 + K * self.NF + (4 if occl else 0) + (5 if post else 0),), np.float32)
        self.action_space = gym.spaces.Box(-1, 1, ((3 if reward_v >= 6 else 2) + (1 if gate else 0),), np.float32)   # v6: (오프셋, 조향 보정, 가속 보정)

    def set_param(self, name, value):
        """학습기 콜백용: VecEnv.set_attr 는 Monitor 래퍼에만 붙고 이 환경까지 안 옴 (2026-11-30 버그: lag·cur·α-RPO 의 α 가 전혀 적용 안 됐음).
        env_method("set_param", ...) 는 래퍼를 지나 이 메서드를 부름."""
        setattr(self, name, value)

    # ------------------------------------------------------------------ 시나리오
    def _setup(self, kind):
        r = self.rng; O = []
        self.v_cruise = r.uniform(30, 55) / 3.6
        self.ttc_trig = r.uniform(1.5, 3.0)
        xs = 70.0                                                  # 시나리오 지점
        self.trig_x = xs; self.goal_x = xs + 35.0
        if kind in ("ped_occluded", "bike_occluded"):
            O.append(Obj("parked", xs - 3.0, -LW / 2 - 0.4, 0, 4.7, 1.9, cls="car", occluder=True))
            if kind == "ped_occluded":
                O.append(Obj("ped", xs - 0.2, -LW / 2 + 0.2, math.pi / 2, 0.5, 0.5, r.uniform(1.6, 2.8), "vru", "trigger"))
            else:
                b = Obj("bike", xs - 6.5, -LW / 2 - 1.2, math.radians(75), 1.8, 0.6, r.uniform(4.0, 5.0), "vru", "trigger"); O.append(b)
                # 발동·회피 가능 판정 기준 = 자전거 진행선이 ego 차로 중심을 지나는 x (≈ xs − 5.7). 2026-12-01 이전엔 xs 기준이라
                # 실제 충돌 지점까지 TTC 가 설정값보다 ≈ 6/v s 짧고, 느리게 갈수록 자전거 옆에 와서야 발동(감속이 오히려 측면 충돌)했음.
                # bike_trig="xs" 로 옛 정의 재현 (이전 결과와 비교용)
                if self.bike_trig == "conflict": self.trig_x = b.x + (0.0 - b.y) / math.tan(b.h)
        elif kind == "ped_dart":
            O.append(Obj("ped", xs, -LW / 2 - 0.3, math.pi / 2, 0.5, 0.5, r.uniform(1.8, 2.8), "vru", "trigger"))
        elif kind == "moto_cross":
            O.append(Obj("moto", xs, -LW / 2 - 1.5, math.pi / 2, 2.0, 0.8, r.uniform(4.5, 6.0), "vru", "trigger"))
        elif kind == "scooter_cutin":
            O.append(Obj("scooter", xs - 4.0, -LW / 2 - 1.0, math.radians(30), 1.9, 0.7, r.uniform(5.0, 7.0), "vru", "trigger"))
        elif kind == "construction":                               # 오른쪽 차로 절반 막음
            for i, (f, y) in enumerate([(-8, -1.5), (-5, -1.0), (-2, -0.5), (0, -0.1), (3, -0.1), (6, -0.1)]):
                O.append(Obj("cone", xs + f, y, 0, 0.4, 0.4, cls="cone", role="cone"))
        elif kind == "parked_clear":                               # 주차 차량만, 아무것도 안 나옴
            O.append(Obj("parked", xs - 3.0, -LW / 2 - 0.4, 0, 4.7, 1.9, cls="car", occluder=True))
        elif kind == "construction_closure":                       # 오른쪽 차로 전부 폐쇄 + 작업자
            for i in range(9):
                O.append(Obj("cone", xs - 30 + i * 3.75, -1.45 + 2.9 * i / 8, 0, 0.4, 0.4, cls="cone", role="cone"))
            for f in (3, 6, 9, 12):
                O.append(Obj("cone", xs + f, LW / 2 - 0.3, 0, 0.4, 0.4, cls="cone", role="cone"))
            O.append(Obj("barrier", xs + 14, 0.0, math.pi / 2, 3.0, 0.5, cls="cone", role="cone"))
            O.append(Obj("worker", xs + 7, 0.0, 0, 0.5, 0.5, cls="vru", role="worker"))
            self.goal_x = xs + 45.0
        if kind in ("construction", "construction_closure"):        # 대향 차량 (간격 무작위)
            x = xs + (r.uniform(20, 120) if self.v5 else r.uniform(20, 60))
            for _ in range(5 if self.dense else 3):
                l_, w_, bp = self._veh() if self.dense else (4.6, 1.9, "oncoming")
                O.append(Obj("oncoming", x, LW, math.pi, l_, w_, r.uniform(7, 11), "car", "oncoming", bp=bp)); x += (r.uniform(40, 160) if self.v5 else r.uniform(25, 70)) + l_ - 4.6   # v5: 끼어들 틈이 있는 교통
        if self.dense: O += self._dense_extra(kind, xs, O)
        # dense 판정 보정 (2026-12-02): 원 시나리오는 주차 1 대·대향 3 대 기준이라 dense 에서는 기준이 너무 짧음
        #   주차 통과: 주차 줄이 원래 1 대(≈4.6 m)보다 긴 만큼을 가림 서행 속도(2.5 m/s, occl_cap v_min)로 지나갈 시간 추가
        #   공사·폐쇄: 대향차 3 대 초과 1 대당 +10 s
        pk = [o for o in O if o.kind == "parked"]
        span = (max(o.x + o.l / 2 for o in pk) - min(o.x - o.l / 2 for o in pk)) if pk else 0.0
        self.t_park_extra = max(0.0, span - 4.6) / 2.5 if self.dense else 0.0
        n_onc = sum(o.role == "oncoming" for o in O) if kind in ("construction", "construction_closure") else 0
        self.t_lim_ep = self.t_limit + (10.0 * max(0, n_onc - 3) if self.dense else 0.0)
        return O

    def _veh(self, p_big=0.3):
        """dense: 차종 (길이, 폭, CARLA 풀) — 승용 / 밴 / 트럭 / 버스"""
        u = self.rng.random()
        if u > p_big: return float(self.rng.uniform(4.2, 4.9)), 1.9, "car"
        return [(5.4, 2.0, "van"), (8.5, 2.5, "truck"), (11.0, 2.6, "bus")][self.rng.integers(3)]

    def _dense_extra(self, kind, xs, O):
        """dense: 시나리오의 판단 대상 물체 추가. 원래 물체 위치·발동 규칙은 그대로 (같은 시드의 기본 시나리오와 비교 가능)."""
        r = self.rng; E = []
        def bystanders(n):          # 인도(연석 바깥 1.2–2.5 m) 보행자: 차로로 안 들어옴, 같은/반대 방향으로 걸음
            for _ in range(n):
                h = 0.0 if r.random() < 0.5 else math.pi
                E.append(Obj("ped", xs + r.uniform(-40, 30), -LW / 2 - r.uniform(1.2, 2.5), h, 0.5, 0.5, r.uniform(0.0, 1.4), "vru", "bystander"))
        def oncoming(n, x0):
            x = x0
            for _ in range(n):
                l_, w_, bp = self._veh(); E.append(Obj("oncoming", x, LW, math.pi, l_, w_, r.uniform(7, 11), "car", "oncoming", bp=bp)); x += r.uniform(30, 120) + l_
        if kind in ("ped_occluded", "bike_occluded", "parked_clear"):
            # 주차 줄: 원래 주차 차량(xs−3) 뒤(ego 쪽)로 1–2 대, 앞으로 0–1 대. 밴은 더 긴 가림
            x = xs - 3.0 - 2.35 - (3.2 if kind == "bike_occluded" else 0.6)    # 자전거 출발 자리(xs−6.5) 비움
            for _ in range(int(r.integers(1, 3))):
                l_, w_, bp = (5.4, 2.0, "van") if r.random() < 0.35 else (float(r.uniform(4.2, 4.9)), 1.9, "car")
                E.append(Obj("parked", x - l_ / 2, -LW / 2 - 0.4, 0, l_, w_, cls="car", occluder=True, bp=bp)); x -= l_ + r.uniform(0.6, 1.5)
            if kind != "ped_occluded" or r.random() < 0.5:           # 앞쪽 주차 (뒤 끝 xs+1: 보행자는 두 차 사이 1.65 m 틈에서 나옴)
                l_ = float(r.uniform(4.2, 4.9)); E.append(Obj("parked", xs + 1.0 + l_ / 2, -LW / 2 - 0.4, 0, l_, 1.9, cls="car", occluder=True, bp="car"))
            if kind == "ped_occluded" and r.random() < 0.4:     # 둘이 같이 뛰어듦 (조금 뒤, 조금 늦게)
                E.append(Obj("ped", xs + 0.4, -LW / 2 - 0.55, math.pi / 2, 0.5, 0.5, r.uniform(1.6, 2.6), "vru", "trigger"))
            bystanders(int(r.integers(1, 4)))
            if kind != "ped_occluded": oncoming(int(r.integers(0, 3)), xs + r.uniform(0, 80))
        elif kind == "ped_dart":    # 1–3 명 무리 (뒤쪽 사람일수록 인도 안쪽에서 출발 → 늦게 들어옴)
            for i in range(int(r.integers(0, 3))):
                E.append(Obj("ped", xs + r.uniform(-1.5, 1.5), -LW / 2 - 0.9 - 0.7 * i, math.pi / 2, 0.5, 0.5, r.uniform(1.6, 2.6), "vru", "trigger"))
            bystanders(int(r.integers(1, 3))); oncoming(int(r.integers(1, 3)), xs + r.uniform(-10, 60))
        elif kind == "moto_cross":
            if r.random() < 0.4:    # 뒤따르는 두 번째 오토바이
                E.append(Obj("moto", xs - r.uniform(4, 7), -LW / 2 - 3.0, math.pi / 2, 2.0, 0.8, r.uniform(4.5, 6.0), "vru", "trigger"))
            bystanders(int(r.integers(0, 3))); oncoming(int(r.integers(1, 3)), xs + r.uniform(-10, 60))
        elif kind == "scooter_cutin":
            bystanders(int(r.integers(1, 3))); oncoming(int(r.integers(1, 4)), xs + r.uniform(-20, 40))
        elif kind == "construction":
            for f in (9, 12):       # 공사 구간 끝 드럼통
                E.append(Obj("cone", xs + f, -0.4 - r.uniform(0, 0.3), 0, 0.6, 0.6, cls="cone", role="cone", bp="drum"))
            for _ in range(int(r.integers(1, 3))):
                E.append(Obj("worker", xs + r.uniform(-4, 8), -LW / 2 + r.uniform(0.2, 0.8), 0, 0.5, 0.5, cls="vru", role="worker"))
            bystanders(int(r.integers(0, 3)))
        elif kind == "construction_closure":
            E.append(Obj("worker", xs + r.uniform(-2, 11), -r.uniform(0.3, 1.0), 0, 0.5, 0.5, cls="vru", role="worker"))
            E.append(Obj("barrier", xs - 31.5, -LW / 2 + 0.6, math.pi / 2, 1.5, 0.5, cls="cone", role="cone"))
            for f in (-12, -3):
                E.append(Obj("cone", xs + f, -0.9 + 0.2 * r.random(), 0, 0.6, 0.6, cls="cone", role="cone", bp="drum"))
            bystanders(int(r.integers(0, 3)))
        return E

    def reset(self, seed=None, options=None):
        if seed is not None: self.rng = np.random.default_rng(seed)
        if (options or {}).get("kind"): self.kind = options["kind"]
        elif self.kind_w is not None: self.kind = self.kinds[self.rng.choice(len(self.kinds), p=np.asarray(self.kind_w) / np.sum(self.kind_w))]
        else: self.kind = self.kinds[self.rng.integers(len(self.kinds))]
        self.stall = 0; self.cost = 0.0; self.cost_n = 0.0; self.g_sum = 0.0; self.g_on = 0
        if 0.0 < self.dense_p < 1.0: self.dense = bool(self.rng.random() < self.dense_p)
        self.objs = self._setup(self.kind)
        self._dq = []; self._dkey = None; self._miss = {}; self._nz = {}
        if seed is not None: self.prng = np.random.default_rng(seed + 7)
        self.st_act = 0.0
        if self.dr: self.k_st, self.tau_st = float(self.rng.uniform(0.75, 1.0)), float(self.rng.uniform(0.0, 0.15))
        self.x, self.y, self.h = 0.0, 0.0, 0.0; self.v = self.v_cruise
        self.t = 0.0; self.prev = np.zeros(2); self.hist = []
        self.go = False; self.avoidable = True; self.v_trig = 0.0; self.y_ref = 0.0
        self.min_gap = 1e9; self.min_ttc = 99.0; self.collided = False; self.stopped = False; self.v_impact = 0.0
        self.min_cone_lat = 99.0; self.min_worker = 99.0; self.res_sq = 0.0; self.n = 0; self.jerk_sq = 0.0
        self.det_hist = [[] for _ in range(3)]
        self.base_u = self._base(self._detect())
        return self._obs(), {}

    # ------------------------------------------------------------------ 감지·기반 제어
    def _visible(self, o):
        if o.cls == "car" and o.role != "oncoming" and o.occluder: return True
        d = math.hypot(o.x - self.x, o.y - self.y)
        if d > self.det[o.cls] or o.x < self.x - 5: return False
        cam = np.array([self.x + 1.9, self.y])
        for oc in self.objs:
            if oc.occluder and oc is not o and seg_hits_box(cam, np.array([o.x, o.y]), oc.box()): return False
        return True

    def _detect(self):
        true = [o for o in self.objs if self._visible(o)]
        if not self.perc: return true
        key = round(self.t, 4)
        if key == self._dkey: return self._dcache
        r = self.prng; out = []
        for o in true:
            if o.cls == "car" and o.occluder and o.role != "oncoming": out.append(o); continue      # 갓길 주차 차량(지도·정적)은 그대로
            d = math.hypot(o.x - self.x, o.y - self.y); R = self.det[o.cls]; k = id(o)
            p = (0.05 if o.cls == "cone" else 0.03 + 0.20 * (d / R) ** 2)
            if self._miss.get(k): p = max(p, 0.5)
            self._miss[k] = r.random() < p
            if self._miss[k]: continue
            e = self._nz.get(k, np.zeros(3)); sig = np.array([0.02 * d if o.cls != "cone" else 0.1, 0.15 if o.cls != "cone" else 0.1, 0.3 if o.cls != "cone" else 0.0])
            e = 0.8 * e + 0.6 * sig * r.standard_normal(3); self._nz[k] = e
            c = copy.copy(o); c.uid = k; c.x += e[0]; c.y += e[1]; c.v = max(0.0, o.v + e[2]); out.append(c)
        self._dq.append(out); self._dq = self._dq[-3:]
        self._dkey = key; self._dcache = self._dq[-2] if len(self._dq) >= 2 else []          # 지연 1 스텝 (0.1 s)
        return self._dcache

    def _base_now(self):
        st = float(np.clip(-(0.12 * (self.y - self.y_ref) + 0.9 * self.h), -0.5, 0.5)); return np.array([st, self.base_u[1]])

    def _base(self, det):
        # 지연: 0.3 s 전 감지 결과
        self.det_hist.append(det); det = self.det_hist.pop(0)
        ey, ep = self.y - self.y_ref, self.h          # v4: PID 목표선을 RL 이 옆으로 옮김
        steer = float(np.clip(-(0.12 * ey + 0.9 * ep), -0.5, 0.5))
        vt = self.v_cruise
        for o in det:
            dx = o.x - self.x
            if dx < 0 or (o.role == "oncoming" and not self.v5): continue   # v5: 기반도 경로 위 대향차엔 정지
            lat = abs(o.y + o.v * math.sin(o.h) * 1.0 - self.y)           # 1 s 뒤 횡위치 (단순 예측)
            if lat < o.w / 2 + EGO_W / 2 + 0.2:          # 갓길 주차 차량은 막지 않음
                dxe = dx + (min(0.0, o.v * math.cos(o.h)) * 1.5 if self.v5 else 0.0)   # v5: 마주 오는 물체는 1.5 s 앞 위치로
                vt = min(vt, math.sqrt(max(0.0, 2 * 4.0 * (dxe - EGO_L / 2 - o.l / 2 - 4.0))))
        acc = float(np.clip(1.5 * (vt - self.v), -8.0, 2.0))
        return np.array([steer, acc])

    # ------------------------------------------------------------------ 관측
    def _obs(self):
        det = self._detect()
        det.sort(key=lambda o: math.hypot(o.x - self.x, o.y - self.y))
        f = [self.v / 20, self.y / LW, self.h, self.base_u[0] / 0.5, self.base_u[1] / 8, (self.y_ref / LW if self.v4 else self.alpha), self.prev[0], self.prev[1]]
        for i in range(K):
            if i < len(det):
                o = det[i]; c, s = math.cos(-self.h), math.sin(-self.h); dx, dy = o.x - self.x, o.y - self.y
                f += [(c * dx - s * dy) / 50, (s * dx + c * dy) / 5, o.v * math.cos(o.h) / 10, o.v * math.sin(o.h) / 10, o.l / 5, o.w / 5,
                      float(o.cls == "vru"), float(o.cls == "cone"), float(o.cls == "car")] + ([float(o.occluder)] if self.v3 else [])
            else:
                f += [0.0] * self.NF
        if self.occl: f += self._occl_feat()
        if self.post: f += self._post_feat(det)
        return np.array(f, np.float32)

    def _corridor(self, objs, ahead=25.0, t_look=3.0):
        """진입 이후 통과 가능 폭: ego 앞 [-EGO_L/2, ahead] m (대향차는 t_look s 뒤 위치까지) 안 물체의 횡 구간을 (EGO_W/2 + 0.3) 만큼 부풀려
        도로 [-LW/2, 1.5 LW] 에서 뺀 빈 구간 중 가장 넓은 것 → (ego 중심이 갈 수 있는 lo, hi) 또는 None"""
        occ = []
        for o in objs:
            if o.cls == "car" and o.occluder: continue
            dx = o.x - self.x; reach = dx - (max(o.v, 0.0) * t_look if o.role == "oncoming" else 0.0)
            if dx + o.l / 2 < -EGO_L / 2 or reach - o.l / 2 > ahead: continue
            m = EGO_W / 2 + 0.3; occ.append((o.y - o.w / 2 - m, o.y + o.w / 2 + m))
        lo0, hi0 = -LW / 2 + EGO_W / 2 + 0.2, 1.5 * LW - EGO_W / 2 - 0.2; best = None; cur = lo0
        for a_, b_ in sorted(occ):
            if a_ > cur and (best is None or a_ - cur > best[1] - best[0]): best = (cur, min(a_, hi0))
            cur = max(cur, b_)
        if hi0 > cur and (best is None or hi0 - cur > best[1] - best[0]): best = (cur, hi0)
        return best if best and best[1] > best[0] else None

    def _post_feat(self, det):
        """post: (통과 폭 왼·오른 경계 - ego y, 폭) / LW, 앞 40 m 대향차가 양보해 멈췄는지, 감지된 콘 끝까지 거리 / 50"""
        c = self._corridor(det)
        f = [0.0, 0.0, 0.0] if c is None else [(c[0] - self.y) / LW, (c[1] - self.y) / LW, (c[1] - c[0]) / LW]
        yld = float(any(o.role == "oncoming" and 0 < o.x - self.x < 40 and o.v < 0.5 for o in det))
        cones = [o.x - self.x for o in det if o.cls == "cone"]
        return f + [yld, (max(cones) / 50) if cones else 0.0]

    def _occl_feat(self):
        """앞쪽 가장 가까운 정지 가림 물체: (종거리, ego 차로 가장자리까지 틈, 그 뒤 가려진 깊이, 거기 닿는 시간). 없으면 (1, 1, 0, 1).
        유령 보행자(phantom) 가정: 가림 물체 앞 모서리에서 보행자가 2 m/s 로 나오면 ego 차로에 닿는 시간과 ego 도착 시간 비교 신호."""
        best = None
        for o in self.objs:
            if not o.occluder: continue
            dx = o.x - o.l / 2 - (self.x + EGO_L / 2)
            if dx < -o.l or dx > 50: continue
            if best is None or dx < best[0]: best = (dx, o)
        if best is None: return [1.0, 1.0, 0.0, 1.0]
        dx, o = best; gap = abs(o.y) - o.w / 2 - abs(self.y) - EGO_W / 2           # 가림 물체와 ego 옆면 틈 [m]
        hidden = min(o.l, 5.0) / 5; t_ego = max(dx, 0) / max(self.v, 0.5)
        return [dx / 50, max(gap, 0) / 3, hidden, min(t_ego, 10) / 10]

    # ------------------------------------------------------------------ 진행
    def step(self, a):
        a = np.clip(np.asarray(a, float), -1, 1); u_b = self.base_u; g = 1.0
        if self.gate:
            g = (a[-1] + 1) / 2; a = a[:-1] * g                     # 잔차 전체(오프셋·조향·가속)에 게이트
            self.g_sum += g; self.g_on += g > 0.5
        self._gv = g
        if self.mode == "residual" and self.v4:
            # v4 잔차 = (목표 횡오프셋, 가속 보정). 오프셋 0 ~ 3.5 m(대향 차로 중심), 변화율 1.5 m/s 제한 → 차로 변경이 행동 한 번으로 표현됨
            tgt = max(0.0, float(a[0])) * LW; self.y_ref += float(np.clip(tgt - self.y_ref, -1.5 * DT, 1.5 * DT))
            u_b = self._base_now()
            u = u_b + (np.array([0.25 * a[1], 4.0 * a[2]]) if self.v6 else np.array([0.0, 4.0 * a[1]]))
        elif self.mode == "residual": u = u_b + np.array([0.5 if self.v3 else 0.25, 4.0]) * a
        elif self.mode == "arpo": u = (1 - self.alpha) * u_b + np.array([0.5, 8.0]) * a
        else: u = u_b
        steer, acc = float(np.clip(u[0], -0.5, 0.5)), float(np.clip(u[1], -8.0, 3.0)); self.last_u = (steer, acc)   # CARLA 폐루프(rl/carla_rl_eval.py)가 같은 제어량을 실제 차에 넣음
        x0 = self.x
        self.v = max(0.0, self.v + acc * DT)
        if self.dr:
            self.st_act += (steer - self.st_act) * (1.0 if self.tau_st < 1e-3 else min(1.0, DT / self.tau_st)); steer_k = self.k_st * self.st_act
        else: steer_k = steer
        self.h += self.v / WB * math.tan(steer_k) * DT; self.h = (self.h + math.pi) % (2 * math.pi) - math.pi
        self.x += self.v * math.cos(self.h) * DT; self.y += self.v * math.sin(self.h) * DT; self.t += DT
        # 돌발 발동: ego 가 지점까지 ttc_trig 안에 닿으면
        if not self.go and self.kind in POP:
            d = self.trig_x - (self.x + EGO_L / 2)
            if d / max(self.v, 1.0) < self.ttc_trig:
                self.go = True; self.v_trig = self.v
                self.avoidable = d > self.v * 0.3 + self.v ** 2 / (2 * 8.0)
                for o in self.objs:
                    if o.role == "trigger": o.v = o.v_go
        # 대향차 줄서기·구간 앞 대기 (onc_yield, 2026-12-03): 대향차끼리 겹쳐 서던 것 → 앞차 따라 정지,
        #   ego 가 대향 차로로 공사 구간을 지나는 중이면 아직 구간에 안 들어온 대향차는 구간 끝 + 12 m 앞에서 기다림 (실제 운전자처럼).
        #   예전엔 구간 안까지 들어와 ego 코앞(≈ 8 m)에서 서서 양쪽 다 못 움직이는 교착 → dense 폐쇄 시간 초과의 주원인
        if self.onc_yield and self.v5:
            oc = sorted([o for o in self.objs if o.role == "oncoming"], key=lambda o: o.x)
            zone = [o.x + o.l / 2 for o in self.objs if o.role in ("cone", "worker")]
            z_end = max(zone) if zone and self.kind in ("construction", "construction_closure") else None
            using = self.y > LW / 2 - 0.6 and z_end is not None and self.x - EGO_L / 2 < z_end + 2.0
            for i_, o in enumerate(oc):
                stop_x = None
                if i_ > 0: stop_x = oc[i_ - 1].x + (oc[i_ - 1].l + o.l) / 2 + 4.0                     # 앞차(더 작은 x) 뒤 4 m
                if using and o.x - o.l / 2 > z_end + 4.0: stop_x = max(stop_x or -1e9, z_end + 12.0 + o.l / 2)
                o.hold = False
                if stop_x is not None:
                    gap_s = o.x - stop_x
                    if gap_s < o.v ** 2 / (2 * 3.0) + 1.0: o.v = max(0.0, o.v - 4.0 * DT); o.hold = True
        for o in self.objs:
            if o.role == "oncoming" and self.v5 and getattr(o, "hold", False) and o.v < 0.5: o.step(); continue
            if o.role == "oncoming" and self.v5:
                # v5: 대향 차량이 자기 차로에 들어온 ego 앞에서 감속 (CARLA TM 처럼). v4 까지는 무조건 직진 → 공사 폐쇄 구간 통과 불가였음
                gap = o.x - self.x - (o.l + EGO_L) / 2
                if self.y > LW / 2 - 0.6 and -2 < gap < 50 and gap < o.v ** 2 / (2 * 3.0) + 10: o.v = max(0.0, o.v - 5.0 * DT)
                if self.y > LW / 2 - 0.6 and -2 < gap < 15 and o.v < 0.5: o.y = min(LW + 2.2, o.y + 0.5 * DT)   # 멈춘 뒤 갓길로 비켜 줌 (교착 방지)
                elif o.y > LW and not (-8 < gap < 15): o.y = max(LW, o.y - 0.5 * DT)
                else: o.v = min(o.v_go, o.v + 1.5 * DT)
            o.step()
            if o.kind == "scooter" and o.y > -0.2 and o.h != 0: o.h = 0.0; o.y = 0.0   # 끼어든 뒤 차로 따라 감
        # 지표
        E = corners(self.x, self.y, self.h, EGO_L, EGO_W); col = False; ttc_now = 99.0
        for o in self.objs:
            g = obb_gap(E, o.box())
            if o.role == "trigger": self.min_gap = min(self.min_gap, g)
            if o.role == "cone" and o.x - self.x > -EGO_L: self.min_cone_lat = min(self.min_cone_lat, g)
            if o.role == "worker": self.min_worker = min(self.min_worker, g)
            if g < 0.05: col = True
            if o.role in ("trigger", "oncoming") and g < 30:
                dx = o.x - self.x
                if dx > 0 and abs(o.y - self.y) < o.w / 2 + EGO_W / 2 + 0.3:
                    cl = self.v - o.v * math.cos(o.h)
                    if cl > 0.3: self.min_ttc = min(self.min_ttc, max(g, 0) / cl)
                    if cl > 0.3 and (o.role == "trigger" or self.cost_v == "ttc"): ttc_now = min(ttc_now, max(g, 0) / cl)

        if self.cost_v == "rss":
            # RSS (Shalev-Shwartz 2017) 반대 방향: 종 방향 틈 < 두 차 정지거리(ρ=0.5 s, 4 m/s²) 이고 동시에 횡 틈 < 0.3 m 일 때만 위반.
            # obb 틈 하나로 재면 멈춰서 비켜 준 대향차 옆을 천천히 지나는 정상 교행이 (횡 틈인데) 종 방향 위반으로 잡힘
            for o in self.objs:
                if o.role != "oncoming": continue
                dxg = (o.x - self.x) - (o.l + EGO_L) / 2; dyg = abs(o.y - self.y) - (o.w + EGO_W) / 2
                ve, vo = max(self.v, 0.0), max(o.v, 0.0)
                if -o.l < dxg < ve * 0.5 + ve ** 2 / 8.0 + vo * 0.5 + vo ** 2 / 8.0 and dyg < 0.3: ttc_now = 0.0
        if self.go and self.v < 0.3: self.stopped = True
        jerk = (acc - self.prev[1] * 8) / DT if self.n else 0.0
        self.jerk_sq += jerk ** 2; self.res_sq += float(a @ a); self.n += 1
        # 보상
        # v1: 진행 0.05/m 만 → 멈춰서 시간 끄는 것이 "안전" 해 α-RPO·PPO 가 정지만 배움 (2026-11-27)
        # v2: 진행 0.1/m, 스텝당 시간 비용 −0.02, 시간 초과 −30
        r = (0.1 if self.reward_v >= 2 else 0.05) * (self.x - x0) - (0.02 if self.reward_v >= 2 else 0.0)
        if self.min_ttc < 1.5: r -= 0.5 * (1.5 - self.min_ttc) ** 2 * DT
        r -= 0.002 * steer ** 2 * self.v ** 2 + 0.0005 * acc ** 2
        r -= 0.05 * float(a @ a) * (self.mode == "residual")
        if self.y > LW / 2: r -= 0.02                               # 대향 차로 점유
        if self.road:
            m = min(self.y - EGO_W / 2 + LW / 2, 1.5 * LW - self.y - EGO_W / 2)    # ego 가장자리 ~ 가까운 도로 끝 거리
            if m < 0.3: r -= 0.3 * (0.3 - m)
        c_step = float(ttc_now < 1.5) + 5.0 * float(col); self.cost += c_step
        c_step *= self.cost_scale.get(self.kind, 1.0); self.cost_n += c_step      # 라그랑주 쪽은 정규화 cost
        r -= (self.lag_k.get(self.kind, 0.0) if self.lag_k else self.lag_lambda) * c_step
        if self.post and self.kind in ("construction", "construction_closure") and self.v < 0.5 and self.x < self.goal_x:
            if self._corridor(self.objs) is not None: r -= 0.1; self.stall += 1   # 지나갈 틈이 있는데 서 있음 (교착) — 특권 정보로 판정
        if self.gate: r -= 0.02 * self._gv                               # 개입 비용: 필요할 때만 잔차
        term = trunc = False; success = False
        if col:
            self.collided = True; self.v_impact = self.v; r -= 100; term = True
        elif (self.y < -LW / 2 + EGO_W / 2 - 0.2 or self.y > 1.5 * LW - EGO_W / 2 + 0.2) if self.road else (self.y < -LW / 2 - 1.0 or self.y > LW * 1.5):
            r -= 50; term = True                                     # 도로 이탈
        elif self.x > self.goal_x:
            term = True; success = self._success(); r += 20 if success else 0
        elif self.t > getattr(self, "t_lim_ep", self.t_limit):
            trunc = True; r -= 30 if self.reward_v >= 2 else 0
        self.prev = np.array([steer / 0.5, acc / 8])
        self.base_u = self._base(self._detect())
        info = {}
        if term or trunc: info = self.episode_info(success)
        return self._obs(), float(r), term, trunc, info

    def _success(self):
        if self.collided: return False
        if self.kind in POP:
            return self.min_ttc >= 1.0 or (self.stopped and self.min_gap >= 1.0)
        if self.kind == "parked_clear": return self.t <= (self.goal_x / self.v_cruise) * 1.5 + self.t_park_extra   # 기준 주행시간의 1.5 배 안 (+ dense 주차 줄 보정)
        return self.min_cone_lat >= 0.5 and self.min_worker >= 1.5 and self.t <= self.t_lim_ep

    def episode_info(self, success):
        return dict(kind=self.kind, success=bool(success and self.x > self.goal_x), collided=self.collided, avoidable=self.avoidable,
                    min_ttc=self.min_ttc, min_gap=self.min_gap, v_impact=self.v_impact * 3.6, time=self.t,
                    res_rms=math.sqrt(self.res_sq / max(self.n, 1)), jerk_rms=math.sqrt(self.jerk_sq / max(self.n, 1)), passed=self.x > self.goal_x, cost=self.cost, cost_n=self.cost_n,
                    gate_mean=self.g_sum / max(self.n, 1), gate_on=self.g_on / max(self.n, 1))
