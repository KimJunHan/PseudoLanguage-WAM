# B2D PID 궤적 추종 환경 (CARLA, 렌더 없음, 동기 20 Hz). WAM 대신 "경로에서 만든 WAM 형식 궤적"을 매 틱 PID 에 넣는다.
#   - plan_speed_5hz : 0.2 s 간격 6 점(0.2..1.2 s), 현재 속도에서 속도 프로파일로 가감속하며 경로를 따라간 위치
#   - plan_spat_2m   : 경로 위 2 m 간격 6 점(2..12 m)
#   둘 다 B2D 라이다 좌표(x 오른쪽, y 전방, 원점 = 자차 중심 후방 0.39 m). PID 잔차 RL 의 학습·평가 공용 환경.
# 시나리오: route(도심 경로 주행) / stop(중간 정지선) / lane_change(3.5 m 횡 이동) — 기준 궤적은 차선 중심(또는 이동 경로) + 속도 프로파일.
import math
import sys

import numpy as np

sys.path.insert(0, "/opt/carla/PythonAPI/carla")
import carla  # noqa: E402
from agents.navigation.global_route_planner import GlobalRoutePlanner  # noqa: E402

import controllers as C  # noqa: E402

DT = 0.05
LIDAR_X = -0.39          # B2D 라이다 원점: 자차 중심 기준 x −0.39 m (CARLA 전방)
A_LAT, A_DEC, A_ACC = 2.5, 2.5, 1.5


def _resample(P, ds=0.5):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    s = np.arange(0, d[-1], ds)
    return np.c_[np.interp(s, d, P[:, 0]), np.interp(s, d, P[:, 1])], s


def _curv(P, s):
    h = np.unwrap(np.arctan2(np.gradient(P[:, 1]), np.gradient(P[:, 0])))
    k = np.gradient(h, s)
    return h, np.convolve(k, np.ones(9) / 9, mode="same")


class Ref:
    """기준 경로 (CARLA 월드 xy, 0.5 m 간격) + 속도 프로파일 v(s)."""

    def __init__(self, P, v_cruise, stops=(), lane_change=None):
        if lane_change is not None:                       # (s0, 길이, 횡 이동[m], 방향 +1 = 오른쪽(CARLA y 오른쪽 기준 왼손 법선))
            P0, s0 = _resample(P)
            h, _ = _curv(P0, s0)
            a, L, D = lane_change
            u = np.clip((s0 - a) / L, 0, 1)
            off = D * (10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5)   # 5 차 다항 이동(최소 jerk)
            n = np.c_[-np.sin(h), np.cos(h)]                    # CARLA 좌표에서 오른쪽 법선
            P = P0 + off[:, None] * n
        self.P, self.s = _resample(P)
        self.h, self.k = _curv(self.P, self.s)
        v = np.minimum(v_cruise, np.sqrt(A_LAT / np.maximum(np.abs(self.k), 1e-4)))
        v[-1] = 0.0
        v[0] = 0.0                                         # 정지 상태에서 출발
        self.stops = list(stops)                           # (s_stop, 정지 시간 s) — 속도 프로파일에 굽지 않고 v_at 의 s_lim·s_go 로 처리
        for i in range(len(v) - 2, -1, -1):                # 감속 제한(뒤에서 앞으로)
            v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2 * A_DEC * (self.s[i + 1] - self.s[i])))
        for i in range(1, len(v)):                         # 가속 제한(앞에서 뒤로) — 출발·정지 후 재출발 기준 속도
            v[i] = min(v[i], math.sqrt(v[i - 1] ** 2 + 2 * A_ACC * (self.s[i] - self.s[i - 1])))
        self.v = v
        self.v_cruise = v_cruise

    def project(self, xy, i0=0, win=80):
        j = slice(max(0, i0 - 5), min(len(self.P), i0 + win))
        d = np.linalg.norm(self.P[j] - xy, axis=1)
        i = j.start + int(np.argmin(d))
        i2 = min(i + 1, len(self.P) - 1)
        t = self.P[i2] - self.P[i]
        L = np.linalg.norm(t) + 1e-9
        r = xy - self.P[i]
        along = float(np.clip(r @ t / L, -0.5, 0.5))
        cte = float((t[0] * r[1] - t[1] * r[0]) / L)       # + = 경로 오른쪽(CARLA 왼손 좌표)
        return i, self.s[i] + along, cte

    def at(self, s):
        s = np.clip(s, 0, self.s[-1])
        return np.c_[np.interp(s, self.s, self.P[:, 0]), np.interp(s, self.s, self.P[:, 1])]

    def v_at(self, s, s_lim=None, s_go=None):
        """기준 속도. s_lim(아직 정지하지 않은 정지선): 그 앞에서 A_DEC 로 감속해 0, 넘어서도 0.
        s_go(정지 후 재출발 위치): 거기서부터 A_ACC 로 가속."""
        v = np.interp(s, self.s, self.v)
        if s_lim is not None:
            v = np.minimum(v, np.sqrt(2 * A_DEC * np.maximum(s_lim - s, 0.0)))
        if s_go is not None:
            v = np.minimum(v, np.sqrt(0.25 + 2 * A_ACC * np.maximum(s - s_go, 0.0)))
        return v


class TrackEnv:
    def __init__(self, host="localhost", port=2200, town="Town05", seed=0, ctrl="b2d"):
        self.ctrl = ctrl                                       # 기반 제어기: b2d | pp_pid | mpc | hybrid (controllers.make)
        self.pm = None if ctrl == "b2d" else C.PedalMap()
        self.client = carla.Client(host, port)
        self.client.set_timeout(120)
        self.rng = np.random.default_rng(seed)
        self.town = None
        self.load(town)
        self.ego = None

    def load(self, town):
        if self.town == town:
            return
        self.world = self.client.load_world(town)
        st = self.world.get_settings()
        st.synchronous_mode, st.fixed_delta_seconds, st.no_rendering_mode = True, DT, True
        self.world.apply_settings(st)
        self.map = self.world.get_map()
        self.grp = GlobalRoutePlanner(self.map, 1.0)
        self.spawns = self.map.get_spawn_points()
        L = carla.CityObjectLabel                           # 맵에 고정 배치된 주차 차량 등(Town10HD 47 대) — 경로가 지나가면 막혀 멈춘다
        obs = [o.bounding_box.location for lb in (L.Car, L.Truck, L.Bus, L.Motorcycle, L.Bicycle)
               for o in self.world.get_environment_objects(lb)]
        self.static_obs = np.array([[q.x, q.y] for q in obs]) if obs else np.zeros((0, 2))
        self.town = town

    def _ok(self, ref, kind):
        """기준 경로 검사: 정적 차량과 2.5 m 이상 떨어짐, 차선 변경이면 이동 후 경로 전체가 주행 차로 위."""
        if len(self.static_obs):
            d = np.linalg.norm(ref.P[:, None, :] - self.static_obs[None], axis=2).min()
            if d < 2.5:
                return False
        if kind == "lane_change":
            for x, y in ref.P[::10]:
                wp = self.map.get_waypoint(carla.Location(x=float(x), y=float(y)), project_to_road=False,
                                           lane_type=carla.LaneType.Driving)
                if wp is None:
                    return False
        return True

    # ------------------------------------------------------------ 시나리오
    def _route(self, min_len=300, max_len=700):
        for _ in range(50):
            a, b = self.rng.choice(len(self.spawns), 2, replace=False)
            r = self.grp.trace_route(self.spawns[a].location, self.spawns[b].location)
            P = np.array([[w.transform.location.x, w.transform.location.y] for w, _ in r])
            if len(P) < 10:
                continue
            L = np.linalg.norm(np.diff(P, axis=0), axis=1).sum()
            if min_len <= L:
                if L > max_len:
                    c = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
                    P = P[c <= max_len]
                return P, self.spawns[a]
        raise RuntimeError("경로 생성 실패")

    def _straight(self, length=250):
        """차선 변경용: 곡률 작은 직선 구간을 경로에서 찾는다."""
        for _ in range(100):
            P, sp = self._route(length, length + 50)
            P2, s = _resample(P)
            _, k = _curv(P2, s)
            if np.abs(k[: int(length / 0.5)]).max() < 0.01:
                return P, sp
        return P, sp

    def reset(self, kind="route", v_kmh=None):
        if self.ego is not None:
            self.ego.destroy()
            self.ego = None
        v = (v_kmh or float(self.rng.choice([20, 30, 40, 50]))) / 3.6
        for _ in range(100):
            if kind == "lane_change":                             # 옆에 주행 차로가 있는 쪽으로만 이동(경로 전체 검사는 _ok)
                P, sp = self._straight()
                wp = self.map.get_waypoint(carla.Location(x=float(P[min(len(P) - 1, 100), 0]), y=float(P[min(len(P) - 1, 100), 1])))
                side = [s for s, n in ((3.5, wp.get_right_lane()), (-3.5, wp.get_left_lane()))
                        if n is not None and n.lane_type == carla.LaneType.Driving]
                if not side:
                    continue
                ref = Ref(P, v, lane_change=(60.0, max(25.0, 2.2 * v * 1.8), float(self.rng.choice(side))))
            elif kind == "stop":
                P, sp = self._route()
                ref = Ref(P, v, stops=[(float(self.rng.uniform(80, 150)), 3.0)])
            else:
                P, sp = self._route()
                ref = Ref(P, v)
            if self._ok(ref, kind):
                break
        else:
            raise RuntimeError(f"{self.town} {kind}: 조건을 만족하는 경로 없음")
        self.ref = ref
        self.kind = kind
        bp = self.world.get_blueprint_library().find("vehicle.lincoln.mkz_2020")
        bp.set_attribute("role_name", "hero")
        tf = carla.Transform(carla.Location(x=float(self.ref.P[0, 0]), y=float(self.ref.P[0, 1]), z=sp.location.z + 0.5),
                             carla.Rotation(yaw=float(np.degrees(self.ref.h[0]))))
        self.ego = self.world.try_spawn_actor(bp, tf)
        if self.ego is None:
            return self.reset(kind, v_kmh)
        for _ in range(20):                                     # 안착
            self.ego.apply_control(carla.VehicleControl(brake=1.0))
            self.world.tick()
        self.pid = C.make(self.ctrl, self.pm)
        self.i, self.t, self.stop_until, self.stopped_at, self.s_go = 0, 0.0, None, {}, None
        self.stuck_t, self.stuck = 0.0, False
        self.prev = dict(steer=0.0, acc=0.0, a=0.0)
        self.log = []
        return self._obs()

    # ------------------------------------------------------------ 상태·궤적
    def _state(self):
        tf = self.ego.get_transform()
        vel = self.ego.get_velocity()
        yaw = math.radians(tf.rotation.yaw)
        fwd = np.array([math.cos(yaw), math.sin(yaw)])
        xy = np.array([tf.location.x, tf.location.y])
        v = float(np.hypot(vel.x, vel.y))
        return xy, yaw, fwd, v

    def _to_lidar(self, pts, xy, yaw):
        """CARLA 월드 xy → B2D 라이다(x 오른쪽, y 전방). CARLA 는 왼손(y 오른쪽)이라 오른쪽 = +y_carla."""
        o = xy + LIDAR_X * np.array([math.cos(yaw), math.sin(yaw)])
        d = pts - o
        f = d @ np.array([math.cos(yaw), math.sin(yaw)])
        r = d @ np.array([-math.sin(yaw), math.cos(yaw)])
        return np.c_[r, f]

    def plans(self, xy, yaw, v, s0):
        """WAM 형식 궤적 두 개. 정지선 대기 중이면 시간 궤적이 제자리."""
        hold = self.stop_until is not None and self.t < self.stop_until
        sl = self.s_lim()
        ts, s, vv = [], s0, v
        for k in range(24):                                     # 0.05 s × 24 = 1.2 s 적분
            vt = 0.0 if hold else self.ref.v_at(s + 1.0, sl, self.s_go)
            a = np.clip((vt - vv) / 0.6, -A_DEC * 1.6, A_ACC * 1.3)
            vv = max(0.0, vv + a * 0.05)
            s += vv * 0.05
            if sl is not None and s > sl:                       # 정지선 너머로 시간 궤적이 나가지 않게
                s, vv = max(sl, s0), 0.0
            if k % 4 == 3:
                ts.append(s)
        temp = self._to_lidar(self.ref.at(np.array(ts)), xy, yaw)
        spat = self._to_lidar(self.ref.at(s0 + np.arange(2, 14, 2.0)), xy, yaw)
        return temp, spat

    def s_lim(self):
        """아직 정지하지 않은 첫 정지선 위치(없으면 None)."""
        rest = [ss for ss, _ in self.ref.stops if ss not in self.stopped_at]
        return min(rest) if rest else None

    def _obs(self):
        xy, yaw, fwd, v = self._state()
        self.i, s0, cte = self.ref.project(xy, self.i)
        # 정지선 도착 판정
        for ss, dur in self.ref.stops:
            if ss not in self.stopped_at and v < 0.1 and s0 > ss - 8 and self.t > 1.0:
                self.stopped_at[ss] = s0 - ss
                self.stop_until = self.t + dur
                self.s_go = s0
        temp, spat = self.plans(xy, yaw, v, s0)
        hdg = (yaw - np.interp(s0, self.ref.s, self.ref.h) + np.pi) % (2 * np.pi) - np.pi
        self.cur = dict(xy=xy, yaw=yaw, v=v, s=s0, cte=cte, hdg=hdg, temp=temp, spat=spat,
                        v_ref=float(0.0 if (self.stop_until is not None and self.t < self.stop_until)
                                    else self.ref.v_at(s0, self.s_lim(), self.s_go)), k=float(np.interp(s0, self.ref.s, self.ref.k)))
        return self.cur

    def base_action(self):
        c = self.cur
        return self.pid(c["temp"], c["spat"], c["v"])

    def step(self, steer, throttle, brake):
        self.ego.apply_control(carla.VehicleControl(steer=float(steer), throttle=float(throttle), brake=float(brake)))
        self.world.tick()
        self.t += DT
        o = self._obs()                                          # 가속도는 CARLA 신호(잡음 큼) 대신 metrics 에서 v·yaw 미분으로 계산
        rec = dict(t=self.t, s=o["s"], cte=o["cte"], hdg=o["hdg"], v=o["v"], v_ref=o["v_ref"], k=o["k"], yaw=o["yaw"],
                   steer=steer, throttle=throttle, brake=brake)
        self.log.append(rec)
        self.stuck_t = self.stuck_t + DT if (o["v"] < 0.1 and o["v_ref"] > 1.0) else 0.0
        self.stuck = self.stuck or self.stuck_t > 5.0              # 기준은 달리라는데 5 s 이상 정지 = 막힘(충돌·교착)
        done = self.stuck or o["s"] >= self.ref.s[-1] - 3.0 or abs(o["cte"]) > 6.0 or self.t > self.ref.s[-1] / max(self.ref.v_cruise, 1) * 3 + 30
        return o, done


def metrics(log, ref, stopped_at, dt=DT):
    """에피소드 지표. 곡선 구간 = |κ| > 0.02 (반경 < 50 m)."""
    L = {k: np.array([r[k] for r in log]) for k in log[0]}
    cte, v, vr = L["cte"], L["v"], L["v_ref"]
    turn = np.abs(L["k"]) > 0.02
    mv = vr > 0.5
    sm = lambda x, n=5: np.convolve(x, np.ones(n) / n, mode="valid")   # noqa: E731  0.25 s 이동평균
    a_lon = sm(np.gradient(v, dt))                               # 종가속도 = 속도 미분
    a_lat = sm(v * np.gradient(np.unwrap(L["yaw"]), dt))         # 횡가속도 = v·요레이트
    jerk = np.diff(a_lon) / dt
    sr = np.diff(L["steer"]) / dt
    return dict(
        done=float(L["s"][-1] >= ref.s[-1] - 3.0), off=float(np.abs(cte).max() > 6.0),
        cte_rms=float(np.sqrt(np.mean(cte ** 2))), cte_p95=float(np.percentile(np.abs(cte), 95)), cte_max=float(np.abs(cte).max()),
        cte_turn_max=float(np.abs(cte[turn]).max()) if turn.any() else 0.0,
        hdg_rms_deg=float(np.degrees(np.sqrt(np.mean(L["hdg"] ** 2)))),
        v_err_rms=float(np.sqrt(np.mean((v - vr)[mv] ** 2))) if mv.any() else 0.0,
        v_over=float(np.maximum(v - vr, 0)[mv].max()) if mv.any() else 0.0,
        jerk_rms=float(np.sqrt(np.mean(jerk ** 2))), a_lat_max=float(np.abs(a_lat).max()),
        a_lon_min=float(a_lon.min()), a_lon_max=float(a_lon.max()),
        steer_rate_rms=float(np.sqrt(np.mean(sr ** 2))),
        brake_frac=float((L["brake"] > 0).mean()), brake_toggles=int((np.diff((L["brake"] > 0).astype(int)) != 0).sum()),
        stop_err=float(list(stopped_at.values())[0]) if stopped_at else float("nan"),
        time=float(L["t"][-1]), length=float(ref.s[-1]))
