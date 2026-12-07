# B2D 에이전트 PID 제어기 사본 (PseudoLanguage-WAM bench2drive/leaderboard/team_code/pid_controller.py + hipad_b2d_agent.py 의 게인·후처리).
# 원본과 동작이 같아야 기준선이 의미 있다 → 계산은 한 줄도 바꾸지 않고, 에이전트 run_step 의 후처리(brake<0.05→0, throttle>brake→brake 0,
# throttle≤0.75)까지 포함한다. use_target_to_aim 은 원본에서 항상 False 라 target 은 각도 계산에만 쓰인다.
from collections import deque

import numpy as np


class PID:
    def __init__(self, K_P=1.0, K_I=0.0, K_D=0.0, n=20):
        self._K_P, self._K_I, self._K_D = K_P, K_I, K_D
        self._window = deque([0 for _ in range(n)], maxlen=n)

    def step(self, error):
        self._window.append(error)
        integral = np.mean(self._window)
        derivative = self._window[-1] - self._window[-2]
        return self._K_P * error + self._K_I * integral + self._K_D * derivative


class B2DPID:
    """에이전트 설정: turn (1.0, 0.75, 0.0, n10), speed (5.0, 0.5, 1.0, n10), waypoint_time 0.2, 20 Hz 매 틱 호출."""

    def __init__(self, max_throttle=0.75, brake_speed=0.4, brake_ratio=1.1, clip_delta=0.25, waypoint_time=0.2):
        self.turn = PID(1.0, 0.75, 0.0, 10)
        self.speed = PID(5.0, 0.5, 1.0, 10)
        self.max_throttle, self.brake_speed, self.brake_ratio = max_throttle, brake_speed, brake_ratio
        self.clip_delta, self.waypoint_time = clip_delta, waypoint_time

    def __call__(self, temp, spat, speed):
        """temp: plan_speed_5hz (6,2), spat: plan_spat_2m (6,2), 라이다 좌표(x 오른쪽, y 전방). speed m/s.
        반환 (steer, throttle, brake, meta) — 에이전트 후처리 적용 후 값."""
        n = len(temp) - 1
        desired = sum(np.linalg.norm(temp[i + 1] - temp[i]) / self.waypoint_time for i in range(n)) / n
        aim_dist = speed * 1
        aim, best = spat[0], 1e5
        for i in range(n):
            norm = np.linalg.norm((spat[i + 1] + spat[i]) / 2.0)
            if abs(aim_dist - best) > abs(aim_dist - norm):
                aim, best = spat[i], norm
        angle = np.degrees(np.pi / 2 - np.arctan2(aim[1], aim[0])) / 90
        steer = float(np.clip(self.turn.step(angle), -1.0, 1.0))
        brake = desired < self.brake_speed or (speed / max(desired, 1e-9)) > self.brake_ratio
        delta = np.clip(desired - speed, 0.0, self.clip_delta)
        throttle = float(np.clip(self.speed.step(delta), 0.0, self.max_throttle))
        throttle = throttle if not brake else 0.0
        brake = float(brake)
        # 에이전트 run_step 후처리
        if brake < 0.05:
            brake = 0.0
        if throttle > brake:
            brake = 0.0
        return steer, min(throttle, 0.75), brake, dict(desired=float(desired), aim=aim, angle=float(angle))
