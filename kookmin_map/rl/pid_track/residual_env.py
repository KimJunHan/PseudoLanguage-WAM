# 잔차 강화학습 환경: 계층 제어(상위 MPC → 하위 PP+PID, controllers.Cascade) 위에 잔차 (Δδ, Δa) 를 더한다.
#   관측: WAM 궤적(spat 6 점·temp 6 점, 후륜축 좌표) + 자차 상태 + 기반 제어 명령 + MPC 오차 + 직전 잔차  (실차·WAM 에이전트에서 다 얻을 수 있는 값만)
#   행동: [-1,1]^2 → Δδ = ±D_RES rad(앞바퀴각), Δa = ±A_RES m/s² (페달 역맵 전 목표 가속도)
#   보상(틱당): 추종(횡·방향·속도) + 승차감(jerk·조향 변화율·횡가속 초과) + 잔차 크기 벌점, 종료 시 이탈·막힘·정지 오차 벌점.
#   (sv 컨테이너) python3 rl/pid_track/train_residual.py ...  — 학습, baseline.py --ctrl cascade --policy <zip> — 평가
import math
import os
import sys
import time

import gymnasium as gym
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import controllers as C  # noqa: E402
from track_env import DT, TrackEnv  # noqa: E402

D_RES, A_RES = 0.05, 1.5                      # 잔차 한계: 앞바퀴각 ±2.9°, 가속 ±1.5 m/s²
OBS_DIM = 24 + 13
W = dict(cte=2.0, hdg=1.0, v=0.2, jerk=0.004, sr=0.5, alat=0.2, res=0.02, prog=0.0)
# v2(res_v2): v1 은 오래 학습할수록 횡 정확도↔속도 추종을 맞바꿈 → 속도 가중을 올리고 과속은 따로 벌점, 정지 오차 벌점 강화
W_SETS = {"v1": dict(W, over=0.0, stop=2.0),
          "v2": dict(W, v=0.5, over=1.0, stop=4.0)}


def features(env, prev_act, meta):
    """관측 벡터 (정규화). env = TrackEnv(ctrl='cascade'), meta = 직전 기반 제어 meta."""
    c = env.cur
    S, T = C.to_vehicle(c["spat"]), C.to_vehicle(c["temp"])
    v = c["v"]
    path = np.r_[S[:, 0] / 12.0, S[:, 1] / 3.0, T[:, 0] / max(10.0, 1.2 * v + 2), T[:, 1] / 3.0]
    st = np.r_[v / 20.0, meta.get("v_cmd", v) / 20.0, meta.get("a_ff", 0.0) / 3.0, meta.get("v_tgt", v) / 20.0,
               meta.get("e_y", 0.0) / 1.0, meta.get("e_psi", 0.0) / 0.2, meta.get("kap0", 0.0) / 0.1,
               meta.get("delta", 0.0) / 0.3, meta.get("a_des", 0.0) / 3.0, env.pid.long.a_meas / 5.0,
               env.prev_steer, prev_act[0], prev_act[1]]
    return np.clip(np.r_[path, st], -5, 5).astype(np.float32)


class ResidualEnv(gym.Env):
    metadata = {}

    def __init__(self, host="localhost", port=2200, towns=("Town03", "Town04", "Town05", "Town10HD"), kinds=("route", "stop", "lane_change"),
                 speeds=(20, 30, 40, 50, 60, 80), eps_per_town=60, seed=0, residual=True, wset="v1"):
        self.host, self.port, self.seed = host, port, seed
        self.W = W_SETS[wset]
        self.env = self._connect(towns[seed % len(towns)])
        self.towns, self.kinds, self.speeds, self.eps_per_town = towns, kinds, speeds, eps_per_town
        self.rng = np.random.default_rng(seed + 1000)
        self.residual = residual
        self.n_ep = 0
        self.observation_space = gym.spaces.Box(-5, 5, (OBS_DIM,), np.float32)
        self.action_space = gym.spaces.Box(-1, 1, (2,), np.float32)

    def _connect(self, town):
        """CARLA 접속(서버 재시작 중이면 최대 15 분 대기 — 호스트 carla_watchdog.sh 가 다시 띄운다)."""
        for k in range(60):
            try:
                return TrackEnv(host=self.host, port=self.port, town=town, seed=self.seed + 7919 * k, ctrl="cascade")
            except RuntimeError as ex:
                print(f"[ResidualEnv:{self.port}] 접속 실패 {k}: {ex}", flush=True)
                time.sleep(15)
        raise RuntimeError(f"CARLA {self.port} 복구 실패")

    def _recover(self):
        town = self.env.town or self.towns[0]
        self.env = self._connect(town)
        self.n_recover = getattr(self, "n_recover", 0) + 1

    def _base(self):
        st, th, br, m = self.env.base_action()
        self.meta = m
        return st, th, br

    def reset(self, seed=None, options=None):
        for _ in range(5):
            try:
                return self._reset()
            except RuntimeError as ex:                       # 서버 죽음(load_world 세그폴트 등) → 재접속 후 다시
                print(f"[ResidualEnv:{self.port}] reset 실패: {ex}", flush=True)
                self._recover()
        return self._reset()

    def _reset(self):
        e = self.env
        if self.n_ep and self.n_ep % self.eps_per_town == 0:
            e.load(self.towns[(self.n_ep // self.eps_per_town) % len(self.towns)])
        self.n_ep += 1
        e.reset(str(self.rng.choice(self.kinds)), float(self.rng.choice(self.speeds)))
        e.prev_steer = 0.0
        self.prev_act = np.zeros(2, np.float32)
        self.v_hist = [e.cur["v"]] * 3
        self.a_s, self.yaw_prev = 0.0, e.cur["yaw"]
        e.pid.res = (0.0, 0.0)
        self._base()                                       # 첫 관측용 meta (상위 MPC 1 회) — 제어기 내부 상태는 되돌린다
        e.pid.reset()
        return features(e, self.prev_act, self.meta), {}

    def step(self, action):
        e = self.env
        act = np.clip(np.asarray(action, np.float32), -1, 1) if self.residual else np.zeros(2, np.float32)
        e.pid.res = (float(act[0]) * D_RES, float(act[1]) * A_RES)
        try:
            st, th, br = self._base()
            o, done = e.step(st, th, br)
        except RuntimeError as ex:                           # 주행 중 서버 죽음 → 이 에피소드는 잘라내고(truncated) 재접속
            print(f"[ResidualEnv:{self.port}] step 실패: {ex}", flush=True)
            self._recover()
            return np.zeros(OBS_DIM, np.float32), 0.0, False, True, {}
        # 승차감 신호: 속도 차분 → 가속(평활) → jerk, 횡가속 = v·요레이트
        v = o["v"]
        a = (v - self.v_hist[-1]) / DT
        a_s_new = 0.7 * self.a_s + 0.3 * a
        jerk = (a_s_new - self.a_s) / DT
        self.a_s = a_s_new
        self.v_hist = self.v_hist[1:] + [v]
        yr = ((o["yaw"] - self.yaw_prev + math.pi) % (2 * math.pi) - math.pi) / DT
        self.yaw_prev = o["yaw"]
        a_lat = v * yr
        sr = (st - e.prev_steer) / DT
        e.prev_steer = st
        W = self.W
        r = -(W["cte"] * o["cte"] ** 2 + W["hdg"] * o["hdg"] ** 2 + W["v"] * (v - o["v_ref"]) ** 2 + W["over"] * max(v - o["v_ref"], 0) ** 2
              + W["jerk"] * min(jerk ** 2, 2500) + W["sr"] * sr ** 2 + W["alat"] * max(abs(a_lat) - 2.5, 0) ** 2
              + W["res"] * float(act @ act))                 # 틱당(에피소드 600~1500 틱 → 합 약 −50~−150)
        info = {}
        if done:
            if abs(o["cte"]) > 6.0:
                r -= 20.0
            if e.stuck:
                r -= 10.0
            for ss, err in e.stopped_at.items():
                r -= W["stop"] * abs(err)
            if e.ref.stops and not e.stopped_at:
                r -= 10.0                                  # 정지선 무시
            info["ep_done"] = float(o["s"] >= e.ref.s[-1] - 3.0)
        self.prev_act = act
        trunc = False
        return features(e, self.prev_act, self.meta), float(r), bool(done), trunc, info
