# WAM 궤적 추종 기반 제어기 — 입력은 B2D PID 와 같다(WAM plan_speed_5hz=temp, plan_spat_2m=spat, 자차 속도).
#   b2d    : 원래 B2D PID (b2d_pid.B2DPID, 기준선)
#   pp_pid : 횡 = 순수 추종(속도 비례 조준 거리), 종 = 속도 PI + 궤적 가속도 피드포워드 → 페달 역맵(연속 브레이크), jerk 제한
#   mpc    : 횡 = 오차 동역학 선형 MPC(곡률 미리보기, 조향 변화 벌점), 종 = 속도 MPC(가속·jerk 벌점) → 페달 역맵
#   hybrid : v < V_LO 는 pp_pid, v > V_HI 는 mpc, 사이는 선형 혼합 (저속 = PP+PID, 고속 = MPC)
# 좌표: temp/spat 는 B2D 라이다 좌표(x 오른쪽, y 전방, 원점 = 차 중심 후방 0.39 m). 내부는 후륜축 기준 X 전방·Y 왼쪽.
# 출력: (steer[-1,1], throttle[0,1], brake[0,1], meta). CARLA steer + = 오른쪽.
import json
import math
import os

import numpy as np

from b2d_pid import B2DPID

WB = 2.84                         # Lincoln MKZ 2020 축간거리
MAX_STEER = math.radians(70.0)    # CARLA 최대 조향각(앞바퀴) — 유효 비율은 _steer_ratio
LIDAR_TO_REAR = -0.39 + WB / 2    # 라이다 원점 → 후륜축: 라이다 좌표 y 에 더하면 후륜축 기준 전방 거리
DT = 0.05
V_LO, V_HI = 8.0, 12.0            # hybrid 혼합 구간 [m/s] (29~43 km/h)


def _steer_ratio(v):
    """명령 대비 실제 바퀴각 비율 (carla_steer_sysid: 4 m/s 0.90, 8 m/s 0.85, 12 m/s 0.81)."""
    return float(np.clip(0.94 - 0.011 * v, 0.7, 0.95))


def delta_to_steer(delta, v):
    """앞바퀴각(rad, + 왼쪽) → CARLA steer(+ 오른쪽)."""
    return float(np.clip(-delta / (MAX_STEER * _steer_ratio(v)), -1, 1))


def to_vehicle(pts):
    """라이다 (x 오른쪽, y 전방) → 후륜축 (X 전방, Y 왼쪽)."""
    p = np.asarray(pts, float)
    return np.c_[p[:, 1] + LIDAR_TO_REAR, -p[:, 0]]


def build_path(temp, spat, origin=True):
    """후륜축 기준 경로 폴리라인: (원점) + spat(2..12 m) + 그보다 먼 temp 점(고속에서 미리보기 연장). 호 길이 s 와 함께.
    origin=True 는 순수 추종용(조준 거리를 원점부터 잰다). MPC 는 False(원점을 넣으면 횡 오차가 항상 0)."""
    S, T = to_vehicle(spat), to_vehicle(temp)
    far = T[T[:, 0] > S[-1, 0] + 1.0]
    P = np.vstack([[[0.0, 0.0]] if origin else np.zeros((0, 2)), S, far])
    keep = np.r_[True, np.linalg.norm(np.diff(P, axis=0), axis=1) > 0.2]
    P = P[keep]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    return P, s


def path_at(P, s, q):
    """호 길이 q 위치(끝 너머는 마지막 구간 방향으로 직선 연장)와 접선각."""
    q = np.atleast_1d(q)
    i = np.clip(np.searchsorted(s, q) - 1, 0, len(s) - 2)
    t = P[i + 1] - P[i]
    L = np.linalg.norm(t, axis=1)[:, None] + 1e-9
    u = t / L
    xy = P[i] + u * (q - s[i])[:, None]
    return xy, np.arctan2(u[:, 1], u[:, 0])


def temp_speed(temp):
    """시간 궤적 → 구간 속도 6 개(0.2 s 간격)와 그 시각."""
    T = np.vstack([[0.0, 0.39], np.asarray(temp, float)])        # 현재 위치 = 차 중심 = 라이다 좌표 (0, 0.39) (원점으로 두면 첫 구간 +1.95 m/s 편향)
    v = np.linalg.norm(np.diff(T, axis=0), axis=1) / 0.2
    return v, np.arange(1, 7) * 0.2 - 0.1


class PedalMap:
    """식별된 페달 맵 a(v, th) / a(v, br) 와 역변환."""

    def __init__(self, path=os.path.join(os.path.dirname(os.path.abspath(__file__)), "pedal_map.json")):
        d = json.load(open(path))
        self.V = np.array(d["V0"], float)
        TH, BR = [0.0] + [t for t in d["TH"] if t > 0], [0.0] + list(d["BR"])
        A = {(r["v0"], r["th"], r["br"]): r["acc"] for r in d["rows"]}
        self.TH, self.BR = np.array(TH), np.array(BR)
        self.At = np.array([[A[(v, t, 0.0)] for t in TH] for v in d["V0"]])                         # (V, TH) 증가
        self.Ab = np.array([[A[(v, 0.0, b)] if b > 0 else A[(v, 0.0, 0.0)] for b in BR] for v in d["V0"]])  # (V, BR) 감소
        # 잡음 정리: 저속 브레이크는 1.5 s 안에 정지해 기울기가 과대(−15~−20) → 고속 행(≥12 m/s) 평균 곡선 하나로,
        # 스로틀은 속도 방향 3 점 중앙값(변속 순간 이상치 제거) 후 단조화.
        hi = self.V >= 12
        self.Ab = np.repeat(self.Ab[hi].mean(0, keepdims=True), len(self.V), 0)
        self.Ab[:, 0] = self.At[:, 0]                             # br=0 = 타력(엔진 브레이크) — 속도별 값 유지
        At = self.At.copy()
        for j in range(len(self.V)):
            lo, up = max(0, j - 1), min(len(self.V), j + 2)
            At[j] = np.median(self.At[lo:up], axis=0)
        self.At = np.maximum.accumulate(At, axis=1)              # 단조화(역변환 안정)
        self.Ab = np.minimum.accumulate(np.minimum(self.Ab, self.Ab[:, :1]), axis=1)

    def _row(self, M, v):
        if v < self.V[0]:                                         # 정지 근처: 타력 감속(엔진 브레이크)은 0 으로 줄어든다 → v=0 행 = 첫 행 − 타력값
            w = max(v, 0.0) / self.V[0]
            return w * M[0] + (1 - w) * (M[0] - self.At[0, 0])
        v = float(np.clip(v, self.V[0], self.V[-1]))
        j = int(np.clip(np.searchsorted(self.V, v) - 1, 0, len(self.V) - 2))
        w = (v - self.V[j]) / (self.V[j + 1] - self.V[j])
        return (1 - w) * M[j] + w * M[j + 1]

    def coast(self, v):
        return float(self._row(self.At, v)[0])

    def inverse(self, a_des, v):
        """원하는 가속도 → (throttle, brake)."""
        at = self._row(self.At, v)
        if a_des >= at[0]:
            return float(np.interp(a_des, at, self.TH)), 0.0
        ab = self._row(self.Ab, v)
        return 0.0, float(np.interp(-a_des, -ab, self.BR))


class _Long:
    """종방향 공통: 목표 가속도 → 페달. 정지 유지·jerk 제한 포함."""

    def __init__(self, pedal, jerk=6.0):
        self.pm, self.jerk, self.a_prev = pedal, jerk, 0.0
        self.v_last, self.a_meas, self.br_gain = None, 0.0, 1.0

    def out(self, a_des, v, v_tgt, urgent=False):
        if v_tgt < 0.3 and v < 0.6:                                 # 정지 유지 (저속 브레이크는 바퀴가 잠기듯 −20 m/s² 라 거의 선 뒤에만)
            self.a_prev = -2.0
            return 0.0, 0.4
        j = self.jerk * (3.0 if urgent else 1.0) * DT
        a = float(np.clip(a_des, self.a_prev - j, self.a_prev + j))
        self.a_prev = a
        th, br = self.pm.inverse(a, v)
        # 측정 가속도(속도 차분, 지수 평활) — 저속 브레이크는 작은 값에도 바퀴가 잠기듯 −20 m/s² 가 나와 ABS 식으로 줄인다
        if self.v_last is not None:
            self.a_meas = 0.6 * self.a_meas + 0.4 * (v - self.v_last) / DT
        self.v_last = v
        if br > 0:
            if not urgent and v < 7.0:
                # 7 m/s 미만: 작은 브레이크(0.01~0.04)도 바퀴가 잠기듯 완전 정지까지 감속(CARLA 특성).
                # 타력만으로 −3.7~−4.6 m/s² 가 나오므로 정지 접근(목표 < 1 m/s)일 때만 작게 쓴다.
                br = min(br, 0.06) if v_tgt < 1.0 else 0.0
            if self.a_meas < a - 2.0:                               # 목표보다 2 m/s² 이상 세게 감속 중 → 브레이크 이득 축소
                self.br_gain = max(0.2, self.br_gain * 0.7)
            else:
                self.br_gain = min(1.0, self.br_gain + 0.05)
            br *= self.br_gain
        return th, br


class PPPID:
    """횡 = 순수 추종, 종 = PI + 피드포워드."""

    def __init__(self, pedal=None, k_ld=0.3, ld0=2.5, ld_min=3.0, ld_max=20.0, kp=0.9, ki=0.15):
        self.pm = pedal or PedalMap()
        self.k_ld, self.ld0, self.ld_min, self.ld_max, self.kp, self.ki = k_ld, ld0, ld_min, ld_max, kp, ki
        self.reset()

    def reset(self):
        self.long, self.integ = _Long(self.pm), 0.0

    def lateral(self, temp, spat, v):
        P, s = build_path(temp, spat)
        ld = float(np.clip(self.ld0 + self.k_ld * v, self.ld_min, self.ld_max))
        (x, y), = path_at(P, s, ld)[0]
        alpha = math.atan2(y, x)
        delta = math.atan2(2 * WB * math.sin(alpha), max(math.hypot(x, y), 1e-3))
        return delta, ld

    def longitudinal(self, temp, v):
        vs, _ = temp_speed(temp)
        v_tgt = float(vs[1:4].mean())                               # 0.3~0.7 s 구간 목표 속도
        a_ff = float(np.polyfit(np.arange(6) * 0.2, vs, 1)[0])     # 궤적 가속도
        e = v_tgt - v
        self.integ = float(np.clip(self.integ + e * DT, -3, 3))
        a_des = float(np.clip(a_ff + self.kp * e + self.ki * self.integ, -7.0, 3.0))
        return a_des, v_tgt

    def __call__(self, temp, spat, v):
        delta, ld = self.lateral(temp, spat, v)
        a_des, v_tgt = self.longitudinal(temp, v)
        th, br = self.long.out(a_des, v, v_tgt, urgent=a_des < -4)
        return delta_to_steer(delta, v), th, br, dict(delta=delta, a_des=a_des, v_tgt=v_tgt, ld=ld)


class MPC:
    """횡: x=[e_y, e_psi], e_y' = v e_psi, e_psi' = v/WB δ − v κ. 종: v' = a. 둘 다 무제약 응축 QP(최소제곱) + 출력 제한."""

    def __init__(self, pedal=None, N=15, h=0.1, qy=1.0, qpsi=2.0, r=0.5, rd=40.0, qv=2.0, ra=0.05, rj=0.3):
        self.pm = pedal or PedalMap()
        self.N, self.h, self.qy, self.qpsi, self.r, self.rd, self.qv, self.ra, self.rj = N, h, qy, qpsi, r, rd, qv, ra, rj
        self.reset()

    def reset(self):
        self.long, self.d_prev, self.a_prev_cmd = _Long(self.pm, jerk=8.0), 0.0, 0.0

    def lateral(self, temp, spat, v):
        N, h = self.N, self.h
        P, s = build_path(temp, spat, origin=False)
        # 현재 오차: 원점(후륜축)을 첫 구간 연장선에 투영(경로 첫 점은 약 3 m 앞이라 뒤로 직선 연장)
        u0 = (P[1] - P[0]) / (np.linalg.norm(P[1] - P[0]) + 1e-9)
        q0 = float(-P[0] @ u0)
        (p0,), (th0,) = path_at(P, s, q0)
        n0 = np.array([-math.sin(th0), math.cos(th0)])
        e_y, e_psi = float(-n0 @ p0), float(-th0)
        vv = max(v, 2.0)
        q = q0 + vv * h * np.arange(N + 1)
        _, th = path_at(P, s, q)
        th = np.unwrap(th)
        kap = np.diff(th) / np.maximum(np.diff(q), 1e-3)           # N 개 곡률
        dff = np.arctan(WB * kap)                                   # 곡률 피드포워드 조향
        A = np.array([[1, vv * h], [0, 1]])
        B = np.array([0.5 * vv * vv / WB * h * h, vv / WB * h])
        E = np.array([-0.5 * vv * vv * h * h, -vv * h])
        # 응축: X = Φ x0 + Γ u + Ψ κ
        Phi = np.zeros((2 * N, 2)); G = np.zeros((2 * N, N)); Fk = np.zeros(2 * N)
        x_free = np.array([e_y, e_psi]); Ak = np.eye(2)
        for k in range(N):
            x_free = A @ x_free + E * kap[k]
            Fk[2 * k:2 * k + 2] = x_free
            for j in range(k + 1):
                G[2 * k:2 * k + 2, j] = np.linalg.matrix_power(A, k - j) @ B
        Q = np.tile([self.qy, self.qpsi], N)
        D = np.eye(N) - np.eye(N, k=-1)
        d0 = np.zeros(N); d0[0] = self.d_prev
        # min |√Q (Fk + G u)|² + r|u − dff|² + rd|D u − d0|²
        H = G.T @ (Q[:, None] * G) + self.r * np.eye(N) + self.rd * D.T @ D
        g = G.T @ (Q * Fk) - self.r * dff - self.rd * D.T @ d0
        u = np.linalg.solve(H, -g)
        self.u_seq = np.clip(u, -MAX_STEER * 0.6, MAX_STEER * 0.6)   # 계층 제어(Cascade)가 예측 경로를 만들 때 사용
        delta = float(self.u_seq[0])
        self.d_prev = delta
        return delta, dict(e_y=e_y, e_psi=e_psi, kap0=float(kap[0]))

    def longitudinal(self, temp, v):
        N, h = self.N, self.h
        vs, ts = temp_speed(temp)
        t = h * np.arange(1, N + 1)
        v_ref = np.interp(t, ts, vs)                                 # 1.2 s 이후는 마지막 값 유지
        L = np.tril(np.ones((N, N))) * h                            # v_k = v0 + L a
        D = np.eye(N) - np.eye(N, k=-1)
        a0 = np.zeros(N); a0[0] = self.a_prev_cmd
        H = self.qv * L.T @ L + self.ra * np.eye(N) + self.rj / h ** 2 * D.T @ D
        g = self.qv * L.T @ (v - v_ref) - self.rj / h ** 2 * D.T @ a0
        a = np.linalg.solve(H, -g)
        self.a_seq = np.clip(a, -7.0, 3.0)
        a_des = float(self.a_seq[0])
        self.a_prev_cmd = a_des
        return a_des, float(vs[1:4].mean())

    def __call__(self, temp, spat, v):
        delta, m = self.lateral(temp, spat, v)
        a_des, v_tgt = self.longitudinal(temp, v)
        th, br = self.long.out(a_des, v, v_tgt, urgent=a_des < -4)
        m.update(delta=delta, a_des=a_des, v_tgt=v_tgt)
        return delta_to_steer(delta, v), th, br, m


class Hybrid:
    """저속 PP+PID, 고속 MPC, V_LO~V_HI 선형 혼합. 두 제어기를 매 틱 모두 돌려 내부 상태를 유지한다."""

    def __init__(self, pedal=None):
        self.pm = pedal or PedalMap()
        self.pp, self.mpc = PPPID(self.pm), MPC(self.pm)
        self.reset()

    def reset(self):
        self.pp.reset(); self.mpc.reset()
        self.long = _Long(self.pm, jerk=8.0)

    def __call__(self, temp, spat, v):
        d1, ld = self.pp.lateral(temp, spat, v)
        a1, vt = self.pp.longitudinal(temp, v)
        d2, m = self.mpc.lateral(temp, spat, v)
        a2, _ = self.mpc.longitudinal(temp, v)
        w = float(np.clip((v - V_LO) / (V_HI - V_LO), 0, 1))
        delta, a_des = (1 - w) * d1 + w * d2, (1 - w) * a1 + w * a2
        th, br = self.long.out(a_des, v, vt, urgent=a_des < -4)
        m.update(delta=delta, a_des=a_des, v_tgt=vt, w_mpc=w, ld=ld)
        return delta_to_steer(delta, v), th, br, m


class Cascade:
    """계층 제어: 상위 MPC(10 Hz) → 최적 조향·가속 열로 예측 궤적과 속도 계획 생성
                  하위 PP(예측 궤적 위 조준점) + PID(계획 속도 추종, MPC 가속 피드포워드) → 페달 역맵.
    잔차 RL 은 하위 명령에 더한다: self.res = (Δδ [rad], Δa [m/s²]) — 매 틱 바깥(RL 래퍼)에서 설정."""

    TAU = 0.3                                                       # 하위 PID 가 따라갈 계획 속도 시점 [s]

    def __init__(self, pedal=None, every=2, k_ld=0.25, ld0=2.5, ld_min=3.0, ld_max=18.0, kp=1.2, ki=0.2):
        self.pm = pedal or PedalMap()
        self.mpc = MPC(self.pm)
        self.every, self.k_ld, self.ld0, self.ld_min, self.ld_max, self.kp, self.ki = every, k_ld, ld0, ld_min, ld_max, kp, ki
        self.reset()

    def reset(self):
        self.mpc.reset()
        self.long, self.integ, self.k, self.plan, self.res = _Long(self.pm, jerk=8.0), 0.0, 0, None, (0.0, 0.0)

    def _upper(self, temp, spat, v):
        """상위 MPC: 조향열 u, 가속열 a → 후륜축 기준 예측 궤적(xy)과 계획 속도열."""
        _, m = self.mpc.lateral(temp, spat, v)
        self.mpc.longitudinal(temp, v)
        h, u, a = self.mpc.h, self.mpc.u_seq, self.mpc.a_seq
        x = y = psi = 0.0
        vv, pts, vs = v, [], []
        for k in range(len(u)):                                     # 운동학 자전거 모델 전진 적분
            vv = max(0.0, vv + a[k] * h)
            x += vv * math.cos(psi) * h
            y += vv * math.sin(psi) * h
            psi += vv / WB * math.tan(u[k]) * h
            pts.append((x, y)); vs.append(vv)
        self.plan = dict(xy=np.array(pts), v=np.array(vs), a=a.copy(), t=h * np.arange(1, len(u) + 1), m=m)

    def __call__(self, temp, spat, v):
        if self.plan is None or self.k % self.every == 0:
            self._upper(temp, spat, v)
            self.t_plan = 0.0
        self.k += 1
        pl = self.plan
        # 하위 횡: 순수 추종 — MPC 예측 궤적 위 조준 거리 Ld 점 (짧으면 WAM 경로로 연장)
        ld = float(np.clip(self.ld0 + self.k_ld * v, self.ld_min, self.ld_max))
        P = np.vstack([[0.0, 0.0], pl["xy"]])
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        if s[-1] < ld:
            Pw, sw = build_path(temp, spat)
            P, s = Pw, sw
        (px, py), = path_at(P, s, ld)[0]
        alpha = math.atan2(py, px)
        delta = math.atan2(2 * WB * math.sin(alpha), max(math.hypot(px, py), 1e-3))
        # 하위 종: PID — 계획 속도(현재 계획 시점 + TAU) 추종 + MPC 가속 피드포워드
        tq = self.t_plan + self.TAU
        v_cmd = float(np.interp(tq, np.r_[0, pl["t"]], np.r_[v if self.t_plan == 0 else pl["v"][0], pl["v"]]))
        a_ff = float(np.interp(self.t_plan, pl["t"] - self.mpc.h, pl["a"]))
        self.t_plan += DT
        e = v_cmd - v
        self.integ = float(np.clip(self.integ + e * DT, -2, 2))
        a_des = a_ff + self.kp * e + self.ki * self.integ
        # 잔차 RL
        d_res, a_res = self.res
        delta, a_des = delta + d_res, float(np.clip(a_des + a_res, -7.0, 3.0))
        vs_w, _ = temp_speed(temp)
        v_tgt = float(vs_w[1:4].mean())
        th, br = self.long.out(a_des, v, v_tgt, urgent=a_des < -4)
        return delta_to_steer(delta, v), th, br, dict(delta=delta, a_des=a_des, v_cmd=v_cmd, a_ff=a_ff, ld=ld, v_tgt=v_tgt, **pl["m"])


def make(name, pedal=None):
    if name == "b2d":
        return B2DPID()
    pm = pedal or PedalMap()
    return {"pp_pid": PPPID, "mpc": MPC, "hybrid": Hybrid, "cascade": Cascade}[name](pm)
