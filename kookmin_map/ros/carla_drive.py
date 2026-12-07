"""HiP-AD planning 으로 CARLA ego 를 주행시키기 위한 보조 모듈 (ros/hipad_node.py 의 drive 모드).

- CarlaRoute: CARLA 지도 차선을 따라 경로를 만들고(교차로에서는 무작위 분기), Bench2Drive leaderboard 와 같은 형식의
  희소 route point (50 m 간격 + RoadOption 이 바뀌는 지점) 와 RoutePlanner 규칙(4 m 이내 point pop,
  target = route[1], command = route[0] 의 option) 으로 HiP-AD 입력 target_point/command 를 만든다.
- pid_control: B2D agent(hipad_b2d_agent.py)의 PIDController 설정·후처리를 그대로 사용해 steer/throttle/brake 계산.
"""
import math
import random
import sys
from collections import deque

import numpy as np

LEFT, RIGHT, STRAIGHT, LANEFOLLOW = 1, 2, 3, 4      # Bench2Drive command (1-based)
CMD_NAME = {LEFT: "LEFT", RIGHT: "RIGHT", STRAIGHT: "STRAIGHT", LANEFOLLOW: "FOLLOW"}


def _dyaw(a, b):
    """CARLA yaw(deg, +=우회전) 차이 b-a 를 [-180,180) 로."""
    return (b - a + 180.0) % 360.0 - 180.0


class CarlaRoute:
    tl_junctions = set()          # 신호등이 있는 교차로 id (HD 맵 정보; hipad_node 가 ego 를 찾을 때 채움)
    stop_lines = []               # 신호 정지선 (road_id, lane_id, s) — 같은 차로에서 s 가 0.6 m 안인 경로 점을 정지선(3)으로

    def __init__(self, cmap, start_loc, step=1.0, sparse=50.0, min_dist=4.0, max_dist=50.0, seed=0, start_yaw=None):
        self.step, self.sparse, self.min_dist, self.max_dist = step, sparse, min_dist, max_dist
        self.rng = random.Random(seed)
        self.wp = self._start_wp(cmap, start_loc, start_yaw)   # dense 경로 생성 커서
        self.route = deque()                            # (xyz[3] CARLA world, option)
        self.dense = deque()                            # 1 m 간격 차선 중심 (xyz, is_junction) — 차선 유지·AEB 용
        self._acc, self._last = 0.0, None
        self.dead = False                               # 경로가 막다른 길 끝에 닿음
        self._push(self.wp, LANEFOLLOW, force=True)
        self._dense(self.wp)

    @staticmethod
    def _start_wp(cmap, loc, yaw):
        """가장 가까운 차선은 반대 방향 차선일 수 있으므로, 주변 주행 차선 중 진행 방향(yaw)과 가장 맞는 것을 고른다."""
        import carla
        wp = cmap.get_waypoint(loc, project_to_road=True, lane_type=carla.LaneType.Driving)
        if yaw is None:
            return wp
        cands = [wp]
        for f in ("get_left_lane", "get_right_lane"):
            n = getattr(wp, f)()
            if n is not None and n.lane_type == carla.LaneType.Driving:
                cands.append(n)
        return min(cands, key=lambda w: abs(_dyaw(yaw, w.transform.rotation.yaw)))

    def lost(self, ego_xyz, T_world_vehicle):
        """경로 이탈 판정: route 시작점과 15 m 이상 떨어졌거나 target 이 ego 뒤쪽."""
        import calib
        if np.linalg.norm(self.route[0][0][:2] - np.asarray(ego_xyz[:2])) > 15 + self.min_dist and \
                np.linalg.norm(self.route[1][0][:2] - np.asarray(ego_xyz[:2])) > 60:
            return True
        return calib.carla_to_lidar(T_world_vehicle, [self.route[1][0]])[0][1] < -2.0

    def _push(self, wp, opt, force=False):
        if force or opt != self._last or self._acc >= self.sparse:
            l = wp.transform.location
            self.route.append((np.array([l.x, l.y, l.z]), opt))
            self._acc = 0.0
        self._last = opt

    _alive = staticmethod(lambda wp, need=600.0: wp_alive(wp, need))

    def _extend(self):
        """경로 한 칸 연장. 막다른 길 끝이면 False (self.dead = True)."""
        if self.dead:
            return False
        nxt = self.wp.next(self.step)
        if not nxt:
            self.dead = True
            return False
        live = [w for w in nxt if self._alive(w)] if len(nxt) > 1 else nxt
        w = self.rng.choice(live or nxt)
        if w.is_junction:                               # 교차로 통과 구간 전체를 하나의 turn option 으로
            seq = [w]
            while seq[-1].is_junction:
                n = seq[-1].next(self.step)
                if not n:
                    break
                seq.append(n[0])
            d = _dyaw(self.wp.transform.rotation.yaw, seq[-1].transform.rotation.yaw)
            opt = RIGHT if d > 30 else LEFT if d < -30 else STRAIGHT
            for s in seq[:-1]:
                self._acc += self.step
                self._push(s, opt)
                self._dense(s)
            w = seq[-1]
        self._acc += self.step
        self._push(w, LANEFOLLOW)
        self._dense(w)
        self.wp = w
        return True

    def _dense(self, wp):
        l = wp.transform.location
        j = 0
        if wp.is_junction:
            j = 2 if wp.get_junction().id in self.tl_junctions else 1
        elif any(r == wp.road_id and ln == wp.lane_id and abs(s_ - wp.s) < 0.6 for r, ln, s_ in self.stop_lines):
            j = 3
        self.dense.append((np.array([l.x, l.y, l.z]), j))     # 0 일반, 1 교차로, 2 신호 교차로, 3 신호 정지선

    def ahead(self, T_world_vehicle, length=40.0):
        """ego 앞쪽 차선 중심 점열(lidar 좌표 xy, x 우·y 전방)과 각 점의 is_junction. 지나간 점은 버린다."""
        import calib
        while len(self.dense) < length / self.step + 10 and self._extend():
            pass
        P = np.array([p for p, _ in self.dense])
        L = calib.carla_to_lidar(T_world_vehicle, P)[:, :2]
        i0 = int(np.argmin(np.hypot(L[:, 0], L[:, 1])))        # ego(lidar 원점 근처)에 가장 가까운 점
        for _ in range(max(0, i0 - 2)):
            self.dense.popleft()
        L = L[max(0, i0 - 2):]
        while len(self.dense) < length / self.step + 10 and self._extend():
            P = np.array([p for p, _ in self.dense])
            L = calib.carla_to_lidar(T_world_vehicle, P)[:, :2]
        junc = np.array([j for _, j in self.dense])
        return L, junc

    def update(self, ego_xyz):
        """B2D RoutePlanner.run_step 과 동일한 pop 규칙. 반환: (target xyz world, command)."""
        while len(self.route) < 4 and self._extend():
            pass
        pos = np.asarray(ego_xyz[:2])
        to_pop, farthest, cum = 0, -np.inf, 0.0
        r = self.route
        for i in range(1, len(r)):
            if cum > self.max_dist:
                break
            cum += np.linalg.norm(r[i][0][:2] - r[i - 1][0][:2])
            d = np.linalg.norm(r[i][0][:2] - pos)
            if d <= self.min_dist and d > farthest:
                farthest, to_pop = d, i
        for _ in range(to_pop):
            if len(r) > 2:
                r.popleft()
        while len(r) < 4 and self._extend():
            pass
        if len(r) < 2:
            r.append(r[-1])
        return r[1][0], r[0][1]

    def at_dead_end(self, ego_xyz, dist=12.0):
        """막다른 길 끝(경로 마지막 점) 근처에 도착했는가 → 노드가 재스폰."""
        return self.dead and np.linalg.norm(self.route[-1][0][:2] - np.asarray(ego_xyz[:2])) < dist

    def preview(self, n=4):
        return [p for p, _ in list(self.route)[:n]]


class PidDriver:
    """hipad_b2d_agent.py 의 PIDController 인자와 제어 후처리를 그대로 재현."""

    def __init__(self, team_code_root="/opt/HiP-AD/bench2drive/leaderboard"):
        if team_code_root not in sys.path:
            sys.path.insert(0, team_code_root)
        from team_code.pid_controller import PIDController
        self.pid = PIDController(turn_KP=1.0, turn_KI=0.75, turn_KD=0.0, turn_n=10,
                                 speed_KP=5.0, speed_KI=0.5, speed_KD=1.0, speed_n=10, waypoint_time=0.2)

    def __call__(self, plan_temp, plan_spat, speed, target_point):
        steer, throttle, brake, meta = self.pid.control_pid(plan_temp, plan_spat, np.float64(speed),
                                                            np.asarray(target_point, np.float64))
        brake = float(brake)
        if brake < 0.05:
            brake = 0.0
        if throttle > brake:
            brake = 0.0
        return (float(np.clip(steer, -1, 1)), float(np.clip(throttle, 0, 0.75)), float(np.clip(brake, 0, 1)),
                meta.get("desired_speed", 0.0))


def chase_spectator(world, ego_tf, back=9.0, up=4.5, pitch=-18.0):
    """CARLA 창(spectator)을 ego 뒤에서 따라가게."""
    import carla
    yaw = math.radians(ego_tf.rotation.yaw)
    loc = ego_tf.location + carla.Location(x=-back * math.cos(yaw), y=-back * math.sin(yaw), z=up)
    world.get_spectator().set_transform(carla.Transform(loc, carla.Rotation(pitch=pitch, yaw=ego_tf.rotation.yaw)))


class EgoMonitor:
    """ego 사고 감지: 충돌 센서(벽·전봇대·차량·보행자 등 모든 충돌), 끼임(가속 중 정지 지속), 차로 이탈."""

    def __init__(self, world, ego, stuck_sec=4.0, idle_sec=15.0, offlane_m=2.8):
        import carla
        self.world, self.ego, self.map = world, ego, world.get_map()
        self.stuck_sec, self.idle_sec, self.offlane_m = stuck_sec, idle_sec, offlane_m
        self.collided = None
        bp = world.get_blueprint_library().find("sensor.other.collision")
        bp.set_attribute("role_name", "hipad_monitor")
        self.sensor = world.spawn_actor(bp, carla.Transform(), attach_to=ego)
        self.sensor.listen(self._on_collision)
        self.reset(0.0)

    def _on_collision(self, ev):
        if self.collided is None:
            self.collided = ev.other_actor.type_id if ev.other_actor else "static"

    def reset(self, t):
        self.collided, self.slow_since, self.idle_since = None, None, None

    def check(self, t, speed, throttle, hold=False):
        """사고 원인 문자열 또는 None. hold=True: SafetyLayer 가 의도적으로 정지시킨 중(적색 신호·AEB) → idle 타이머 정지
        (단, 60 s 이상이면 오검출로 보고 idle 처리)."""
        if self.collided is not None:
            return f"collision({self.collided})"
        if throttle > 0.3 and speed < 0.3:
            self.slow_since = t if self.slow_since is None else self.slow_since
            if t - self.slow_since > self.stuck_sec:
                return "stuck"
        else:
            self.slow_since = None
        # 충돌 후 모델이 브레이크만 유지하는 경우 등: 신호 대기(통상 < 15 s)보다 긴 정지
        if speed < 0.3:
            self.idle_since = t if self.idle_since is None else self.idle_since
            if t - self.idle_since > (60.0 if hold else self.idle_sec):
                return "idle-hold" if hold else "idle"
        else:
            self.idle_since = None
        loc = self.ego.get_location()
        wp = self.map.get_waypoint(loc, project_to_road=True)
        if wp is None or loc.distance(wp.transform.location) > max(self.offlane_m, wp.lane_width / 2 + 1.0):
            return "off-lane"
        return None

    def destroy(self):
        try:
            self.sensor.stop()
            self.sensor.destroy()
        except RuntimeError:
            pass


def wp_alive(wp, need=600.0, seen=None):
    """wp 에서 need m 이상 계속 갈 수 있는지(막다른 길 아님). 사용자 지도(국민대 등)는 막다른 길이 있다."""
    if need <= 0:
        return True
    seen = set() if seen is None else seen
    key = (wp.road_id, wp.lane_id, int(wp.s // 10))
    if key in seen:
        return True                                     # 순환 → 계속 갈 수 있음
    seen.add(key)
    return any(wp_alive(n, need - 10.0, seen) for n in wp.next(10.0))


def respawn(world, ego, rng, clear_m=20.0):
    """주변 clear_m 안에 차량이 없는 spawn point 로 ego 를 순간이동(정지 상태). 반환: 새 transform."""
    import carla
    others = [a.get_location() for a in world.get_actors().filter("vehicle.*") if a.id != ego.id]
    cmap = world.get_map()
    sps = world.get_map().get_spawn_points()
    rng.shuffle(sps)
    live = [s for s in sps if wp_alive(cmap.get_waypoint(s.location))]   # 막다른 길로 향하는 지점 제외
    sps = live or sps
    sp = next((s for s in sps if all(s.location.distance(o) > clear_m for o in others)), sps[0])
    sp.location.z += 0.3
    ego.set_target_velocity(carla.Vector3D())
    ego.set_target_angular_velocity(carla.Vector3D())
    ego.set_transform(sp)
    return sp


def draw_ego_marker(world, ego_tf, life=0.6):
    """CARLA 창에서 ego 를 구분하는 표시. ego 카메라 시야(수직 ±39° 이내) 밖인 차량 바로 위 7 m 에 그린다."""
    import carla
    top = ego_tf.location + carla.Location(z=7.0)
    world.debug.draw_arrow(top + carla.Location(z=2.0), top, thickness=0.25, arrow_size=0.6,
                           color=carla.Color(0, 220, 255), life_time=life)
    world.debug.draw_string(top + carla.Location(z=2.4), "HiP-AD EGO", color=carla.Color(0, 220, 255), life_time=life)


# --------------------------------------------------------------------------- 시각화
# CARLA world.debug.draw_* 는 ego 카메라 센서 영상에도 렌더링되어 HiP-AD 입력을 오염시키므로 쓰지 않는다.
# 대신 ego 를 따라가는 별도 관찰 카메라 영상 위에 OpenCV 로 그려 독립 창(HiP-AD view)에 띄운다.
STALE_ROLES = ("hipad_viewer", "hipad_monitor")
MAP_COLORS = {0: (235, 235, 235), 1: (40, 220, 255), 2: (0, 140, 255), 3: (255, 160, 40)}   # BGR
MAP_NAMES = ["Broken", "Solid", "SolidSolid", "Center"]
LIDAR_GROUND_Z = -1.84 + 0.05          # lidar 원점은 ego 원점(지면) 위 1.84 m


def destroy_stale(world):
    """이전 노드 실행이 남긴 관찰 카메라·충돌 센서 제거."""
    for a in world.get_actors().filter("sensor.*"):
        if a.attributes.get("role_name") in STALE_ROLES:
            try:
                a.destroy()
            except RuntimeError:
                pass


def lidar_to_world(T_world_vehicle, pts):
    """B2D lidar 좌표 점들(N,2|3) → CARLA world. calib.carla_to_lidar 의 역변환."""
    import calib
    p = np.atleast_2d(np.asarray(pts, np.float64))
    if p.shape[1] == 2:
        p = np.c_[p, np.full(len(p), LIDAR_GROUND_Z)]
    e = (calib.LIDAR2EGO @ np.c_[p, np.ones(len(p))].T).T
    e[:, 1] *= -1                                                # ego(y-left) → CARLA vehicle(y-right)
    return (T_world_vehicle @ e.T).T[:, :3]


def box_corners_lidar(b):
    """HiP-AD box [x,y,z,l,w,h,heading] → lidar 좌표 8 꼭짓점 (아래 4, 위 4). z 는 중심."""
    x, y, z, l, w, h, hd = b[:7]
    f, s = np.array([math.cos(hd), math.sin(hd)]), np.array([-math.sin(hd), math.cos(hd)])
    c2 = [np.array([x, y]) + sx * l / 2 * f + sy * w / 2 * s for sx, sy in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
    return np.array([[*c, z - h / 2] for c in c2] + [[*c, z + h / 2] for c in c2])


class ChaseViewer:
    """ego 뒤 위쪽 관찰 카메라 + 오버레이(GP waypoint, HiP-AD 계획 waypoint, 3D 박스·추적 ID·궤적, 벡터맵).
    spectator(CARLA 창)도 매 sim tick 마다 같은 위치로 옮겨 HiP-AD 추론 주기와 무관하게 부드럽게 따라간다."""

    def __init__(self, world, ego, w=1280, h=720, fov=90.0, back=10.0, up=6.0, pitch=-22.0):
        import threading
        import carla
        self.world, self.ego, self.W, self.H = world, ego, w, h
        self.f = w / (2 * math.tan(math.radians(fov) / 2))
        self.rel = carla.Transform(carla.Location(x=-back, z=up), carla.Rotation(pitch=pitch))
        bp = world.get_blueprint_library().find("sensor.camera.rgb")
        bp.set_attribute("image_size_x", str(w))
        bp.set_attribute("image_size_y", str(h))
        bp.set_attribute("fov", str(fov))
        bp.set_attribute("role_name", "hipad_viewer")
        self.cam = world.spawn_actor(bp, self.rel, attach_to=ego)
        self.lock = threading.Lock()
        self.frame, self.layers, self.hud = None, {}, []
        self.tracks = {}                      # id → deque of world xyz (추적 궤적)
        self.cam.listen(self._on_image)
        self.tick_cb = world.on_tick(self._on_tick)
        self.running = True
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()

    # ---- carla 콜백
    def _on_tick(self, snap):
        a = snap.find(self.ego.id)
        if a is None:
            return
        try:
            # 주의: carla.Transform.transform(loc) 은 인자를 제자리 변경하므로 쓰지 않는다 (spectator 가 누적 이동했었음)
            chase_spectator(self.world, a.get_transform(), back=-self.rel.location.x, up=self.rel.location.z,
                            pitch=self.rel.rotation.pitch)
        except RuntimeError:
            pass

    def _on_image(self, img):
        a = np.frombuffer(img.raw_data, np.uint8).reshape(img.height, img.width, 4)[:, :, :3].copy()
        with self.lock:
            self.frame = (a, np.array(img.transform.get_inverse_matrix()))

    # ---- 노드에서 호출: HiP-AD 결과를 world 좌표 레이어로 저장
    def update(self, T, route_pts, target_w, out, hud):
        L = {}
        L["gp"] = np.array(route_pts)
        L["target"] = np.asarray(target_w)[None]
        for k in ("plan_spat", "plan_temp"):
            if k in out:
                L[k] = lidar_to_world(T, np.r_[[[0.0, 0.0]], out[k]])
        L["map"] = [(lidar_to_world(T, v), int(lb)) for v, lb, _ in out.get("map", [])]
        # 예측 주행가능 차로: Center 선 ±1.75 m (lidar 평면에서 법선 방향 offset)
        L["lane_area"] = []
        for v, lb, _ in out.get("map", []):
            if lb != 3 or len(v) < 2:
                continue
            d = np.gradient(v, axis=0)
            n = np.c_[-d[:, 1], d[:, 0]] / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-6)
            L["lane_area"].append(lidar_to_world(T, np.r_[v + 1.75 * n, (v - 1.75 * n)[::-1]]))
        # 비교용 실제 차선 중심선 (CARLA 지도, ego 주변 40 m)
        if not hasattr(self, "_gt_lanes"):
            self._gt_lanes = [np.array([[w.transform.location.x, w.transform.location.y, w.transform.location.z + 0.05]
                                        for w in seg]) for seg in self._lane_segments()]
        ex, ey = T[0, 3], T[1, 3]
        L["gt_lanes"] = [g for g in self._gt_lanes if np.min(np.hypot(g[:, 0] - ex, g[:, 1] - ey)) < 40]
        boxes = []
        seen = set()
        for b, name, s, tid in zip(out["boxes"], out["names"], out["scores"], out.get("ids", [-1] * len(out["boxes"]))):
            cw = lidar_to_world(T, box_corners_lidar(b))
            boxes.append((cw, f"{name} #{tid}" if tid >= 0 else name, float(s), int(tid)))
            if tid >= 0:
                from collections import deque as _dq
                self.tracks.setdefault(int(tid), _dq(maxlen=15)).append(cw[:4].mean(0))
                seen.add(int(tid))
        for tid in [t for t in self.tracks if t not in seen]:
            if len(self.tracks[tid]) and tid not in seen:
                self.tracks[tid].popleft() if len(self.tracks[tid]) > 1 else self.tracks.pop(tid)
        L["boxes"] = boxes
        L["tracks"] = {t: np.array(q) for t, q in self.tracks.items() if len(q) > 1}
        with self.lock:
            self.layers, self.hud = L, hud

    def _lane_segments(self, step=1.0):
        """CARLA 지도의 모든 주행 차선 중심선을 점열로."""
        segs = []
        for a, b in self.world.get_map().get_topology():
            seg, w = [a], a
            for _ in range(500):
                n = w.next(step)
                if not n:
                    break
                w = min(n, key=lambda x: x.transform.location.distance(b.transform.location))
                seg.append(w)
                if w.transform.location.distance(b.transform.location) < step:
                    break
            segs.append(seg)
        return segs

    # ---- 그리기
    def _proj(self, Tinv, P):
        P = np.atleast_2d(P)
        c = (Tinv @ np.c_[P, np.ones(len(P))].T).T                  # UE camera: x 전방, y 우, z 상
        ok = c[:, 0] > 0.5
        u = self.f * c[:, 1] / np.maximum(c[:, 0], 1e-3) + self.W / 2
        v = -self.f * c[:, 2] / np.maximum(c[:, 0], 1e-3) + self.H / 2
        return np.c_[u, v].astype(np.int32), ok

    def _poly(self, im, Tinv, P, col, th=2, dots=0):
        import cv2
        uv, ok = self._proj(Tinv, P)
        for i in range(len(uv) - 1):
            if ok[i] and ok[i + 1]:
                cv2.line(im, tuple(uv[i]), tuple(uv[i + 1]), col, th, cv2.LINE_AA)
        if dots:
            for p, o in zip(uv, ok):
                if o:
                    cv2.circle(im, tuple(p), dots, col, -1, cv2.LINE_AA)

    def _draw(self, im, Tinv, L, hud):
        import cv2
        import cv2 as _cv
        ov = im.copy()
        for poly in L.get("lane_area", []):
            uv, ok = self._proj(Tinv, poly)
            if ok.all():
                _cv.fillPoly(ov, [uv], (255, 140, 30))
        _cv.addWeighted(ov, 0.25, im, 0.75, 0, dst=im)
        for g in L.get("gt_lanes", []):
            self._poly(im, Tinv, g, (150, 150, 150), 1)
        for pts, lb in L.get("map", []):
            self._poly(im, Tinv, pts, MAP_COLORS.get(lb, (200, 200, 200)), 2)
        if len(L.get("gp", [])):
            self._poly(im, Tinv, L["gp"], (0, 215, 255), 1, dots=7)       # GP waypoint (route point)
        if "target" in L:
            self._poly(im, Tinv, L["target"], (0, 0, 255), 1, dots=10)
        if "plan_spat" in L:
            self._poly(im, Tinv, L["plan_spat"], (60, 230, 60), 3, dots=4)
        if "plan_temp" in L:
            self._poly(im, Tinv, L["plan_temp"], (255, 120, 40), 1, dots=5)
        for tid, tr in L.get("tracks", {}).items():
            self._poly(im, Tinv, tr, self._id_col(tid), 2)
        for cw, label, s, tid in L.get("boxes", []):
            col = self._id_col(tid)
            uv, ok = self._proj(Tinv, cw)
            for i, j in ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)):
                if ok[i] and ok[j]:
                    cv2.line(im, tuple(uv[i]), tuple(uv[j]), col, 2, cv2.LINE_AA)
            if ok[4]:
                top = uv[4:].min(0)
                cv2.putText(im, f"{label} {s:.2f}", (int(uv[4:, 0].mean()) - 40, int(top[1]) - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
        # 범례 + 상태
        y = 24
        for txt, col in hud + [("GP waypoint", (0, 215, 255)), ("target point", (0, 0, 255)),
                               ("HiP-AD plan (spatial 2m)", (60, 230, 60)), ("HiP-AD plan (5Hz temporal)", (255, 120, 40))] + \
                [(f"HiP-AD map: {n}" + (" (lane centerline) + lane area +-1.75m" if n == "Center" else " (lane marking)"),
                  MAP_COLORS[i]) for i, n in enumerate(MAP_NAMES)] + [("GT lane centerline (CARLA map)", (150, 150, 150))]:
            cv2.putText(im, txt, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(im, txt, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1, cv2.LINE_AA)
            y += 22

    @staticmethod
    def _id_col(tid):
        if tid < 0:
            return (0, 255, 255)
        r = random.Random(tid * 7919)
        return tuple(int(60 + r.random() * 195) for _ in range(3))

    def _loop(self):
        import time
        import cv2
        cv2.namedWindow("HiP-AD view", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("HiP-AD view", self.W, self.H)
        try:
            cv2.setWindowProperty("HiP-AD view", cv2.WND_PROP_TOPMOST, 1)   # rviz 위에 표시
        except cv2.error:
            pass
        last = None
        while self.running:
            with self.lock:
                fr, L, hud = self.frame, self.layers, list(self.hud)
            if fr is not None and fr is not last:
                last = fr
                im = fr[0].copy()
                try:
                    self._draw(im, fr[1], L, hud)
                except Exception:  # noqa: BLE001  시각화 오류로 주행이 멈추지 않게
                    import traceback
                    if not getattr(self, "_err_shown", False):
                        self._err_shown = True
                        traceback.print_exc()
                cv2.imshow("HiP-AD view", im)
            cv2.waitKey(15)
            time.sleep(0.005)

    def destroy(self):
        self.running = False
        try:
            self.world.remove_on_tick(self.tick_cb)
            self.cam.stop()
            self.cam.destroy()
        except RuntimeError:
            pass


class SafetyLayer:
    """HiP-AD 계획 + B2D PID 출력 위에 얹는 보정 계층 (drive 모드). 근거: 실주행 로그에서
    ① 회전 후 계획 경로가 route(차선 중심)와 어긋난 채 유지되어 차선 이탈, ② 앞차 후면을 검출해도 감속하지 않아 추돌,
    ③ 적색 신호 무시, ④ 정지 장애물(주차 차량·공사 구간) 앞에서 회피 없이 정지, ⑤ 길가의 보행자 때문에 무한 정지가
    관찰됨 — 모두 B2D 종단간 모델의 알려진 약점.

    - 차선 유지: route 차선 중심(지도 = Autoware 가 쓰는 HD map 과 같은 정보)을 (회피 중이면 횡이동한) 기준 경로로
      pure-pursuit 조향을 만들고, 횡오차·계획/경로 방향 차이가 클수록 PID 조향보다 가중한다.
    - 곡선 속도 제한: 경로 곡률로 v_max = sqrt(a_lat / κ).
    - 객체 추적: HiP-AD 박스를 world 좌표로 바꿔 프레임 간 최근접 연결 → 속도 추정(HiP-AD 속도 출력은 신뢰도가 낮았다).
    - 회피(nudge): 기준 경로 통로 안 첫 장애물이 정지(1 s 이상 관찰·속도 < 0.7 m/s) 차량·콘·기타이면, 그로부터 15 m 안의
      정지 장애물 묶음(테이퍼된 공사 콘 등) 전체를 왼쪽으로 지나갈 오프셋(가장자리 + ego 반폭 + 0.5 m, 최대 3.4 m)만큼
      기준 경로를 옮긴다. 옮긴 통로에 다른 객체(반대차선 접근 차량 등)가 없을 때만 실행, 묶음의 마지막 장애물을 5 m
      지나면 복귀. 회피 중 최고 30 km/h. 앞 ~50 m 안에 교차로가 있거나, 차량이 차로 중앙(횡 0.5 m 이내)에 서 있으면
      (신호·정체 대기 행렬일 가능성) 회피하지 않고 정지/추종한다.
    - 속도: HiP-AD 계획 속도(B2D 학습 분포, 저속) 대신 목표 속도를 직접 정한다. 순항 cruise_kmh(기본 60)·상한
      max_kmh(기본 120)에서 곡선(a_lat, 80 m 전방 곡률을 감속도 3.5 m/s² 로 미리 반영)·선행 객체 추종
      sqrt(2a(gap−6))·적색 신호 정지·회피 제한(30 km/h)·보행자 구역(전방 40 m·횡 6 m 안 보행자/자전거 → 30 km/h,
      20 m·4 m 안 → 20 km/h; 공사 콘도 같은 구역 처리 — 작아서 ~20 m 에서야 검출됨)으로 낮춘다. 고속(> 36 km/h)에서는 조향도 경로 추종 우선.
    - AEB: 통로 안 객체까지 거리 < 3 + 0.6v + v²/12 이면 정지. 보행자·자전거·기타는 추적 속도로 2 s 이동을 예측해
      통로에 들어오면 통로 안으로 본다. ego 옆(앞뒤 ±4 m, 1.2 m 이내)에 붙는 보행자·자전거도 정지(측후방 충돌 방지).
    - 신호: HD 맵으로 경로상 신호 교차로와 정지선(교차로 진입점)을 알고, 색은 HiP-AD traffic_light 검출을 전방 영상에
      투영해 HSV 로 판정한다. 적·황 → 정지선 정지, 녹 → 통과, 색 모름 → 가시 거리(D_VIS 13 m)에서 설 수 있게 접근 감속
      (HiP-AD 는 신호등을 정지선 ~8 m 앞에서야 잡음). 적·황색은 정지선 25 m 안에서 녹색을 볼 때까지 래치
      (대기 중 검출이 끊겨도 진입 안 함), 정지선에서도 색을 모르면 정지 4 s 후 서행. 황색은 4.5 m/s² 로 못 서면 통과.
    """
    OBST = {"car", "van", "truck", "bicycle", "pedestrian", "others", "traffic_cone"}
    NUDGE_OK = {"car", "van", "truck", "others", "traffic_cone"}       # 보행자·자전거는 움직일 수 있어 회피 대신 정지

    def __init__(self, a_lat=2.5, ego_half_w=1.1, cruise_kmh=60.0, max_kmh=120.0):
        self.a_lat, self.half_w = a_lat, ego_half_w
        self.cruise, self.vmax = cruise_kmh / 3.6, max_kmh / 3.6
        self.v_t = 0.0
        self.tl_mem = (None, -1e9)                    # (최근 본 신호 색, sim 시각)
        self.FRONT = 2.8                              # lidar 원점 → 앞 범퍼 (m)
        self.after_line = False                       # 신호 정지선은 지났고 아직 교차로 진입 전
        self.D_VIS = 8.0                              # HiP-AD 가 신호등을 처음 잡는 정지선까지 거리 (실측 ~7–9 m)
        self.unk_t0 = None
        self.state = ""
        self.tracks = {}           # id → dict(p=world xy, t0, t, v, name, w)
        self.next_id = 0
        self.off, self.off_tgt, self.nudge_obj = 0.0, 0.0, None
        self.stop_since, self.creep_until = None, -1.0

    # ---------------------------------------------------------------- geometry
    @staticmethod
    def _along(path, p):
        """경로 polyline 위 최근접점: (경로상 누적거리 s, 부호 있는 횡거리 d[+ = 경로 진행방향 오른쪽])."""
        seg = np.diff(path, axis=0)
        L = np.linalg.norm(seg, axis=1) + 1e-6
        t = np.clip(np.einsum("ij,ij->i", p - path[:-1], seg) / L ** 2, 0, 1)
        q = path[:-1] + seg * t[:, None]
        r = p - q
        d = np.hypot(*r.T)
        i = int(np.argmin(d))
        side = np.sign(seg[i, 1] * r[i, 0] - seg[i, 0] * r[i, 1]) or 1.0     # 진행방향 기준 오른쪽(+)
        return float(np.r_[0, np.cumsum(L)][i] + t[i] * L[i]), float(side * d[i])

    @staticmethod
    def _shift(path, off):
        """경로를 진행방향 오른쪽(+)으로 off m 평행이동 (lidar: x 우, y 전방)."""
        if abs(off) < 1e-3:
            return path
        d = np.gradient(path, axis=0)
        d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
        return path + off * np.c_[d[:, 1], -d[:, 0]]

    # ---------------------------------------------------------------- tracking
    def _track(self, T, t, out):
        """HiP-AD 박스 → world 좌표 추적, 각 박스에 track dict 를 대응."""
        boxes = out["boxes"]
        if len(boxes) == 0:
            self.tracks = {k: v for k, v in self.tracks.items() if t - v["t"] < 1.0}
            return []
        W = lidar_to_world(T, np.asarray(boxes)[:, :2])[:, :2]
        used, res = set(), []
        for b, name, p in zip(boxes, out["names"], W):
            best, bd = None, 2.5
            for k, tr in self.tracks.items():
                if k in used:
                    continue
                d = float(np.hypot(*(tr["p"] - p)))
                if d < bd:
                    best, bd = k, d
            if best is None:
                best = self.next_id
                self.next_id += 1
                self.tracks[best] = dict(p=p, t0=t, t=t, v=0.0, vel=np.zeros(2), name=name)
            else:
                tr = self.tracks[best]
                dt = max(t - tr["t"], 1e-3)
                tr["vel"] = 0.7 * tr["vel"] + 0.3 * (p - tr["p"]) / dt
                tr["v"] = float(np.hypot(*tr["vel"]))
                tr["p"], tr["t"], tr["name"] = p, t, name
            used.add(best)
            res.append(self.tracks[best] | {"id": best})
        self.tracks = {k: v for k, v in self.tracks.items() if t - v["t"] < 1.0}
        return res

    # ---------------------------------------------------------------- traffic light
    def tl_detect(self, img, P, out):
        """진행 방향 앞 HiP-AD traffic_light 검출을 전방 영상에 투영해 HSV 로 색 판정. [(y m, 'red'|'yellow'|'green'), ...]"""
        import cv2
        res = []
        for b, name in zip(out["boxes"], out["names"]):
            if name != "traffic_light" or not (3.0 < b[1] < 60.0 and -4.0 < b[0] < 14.0) \
                    or b[2] < LIDAR_GROUND_Z + 2.0:          # 신호등은 지면 2 m 위 (낮은 기준에서 차량 후미등 오검출 배제)
                continue
            c = (P @ np.c_[box_corners_lidar(b), np.ones(8)].T).T
            if (c[:, 2] < 0.5).any():
                continue
            uv = c[:, :2] / c[:, 2:3]
            x0, y0 = np.floor(uv.min(0)).astype(int) - 2
            x1, y1 = np.ceil(uv.max(0)).astype(int) + 2
            x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, img.shape[1]), min(y1, img.shape[0])
            if x1 - x0 < 3 or y1 - y0 < 3:
                continue
            hsv = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
            h, s_, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
            lit = (s_ > 90) & (v > 150)
            cnt = dict(red=int((lit & ((h < 12) | (h > 165))).sum()),
                       yellow=int((lit & (h >= 15) & (h < 35)).sum()),
                       green=int((lit & (h >= 45) & (h < 95)).sum()))
            col = max(cnt, key=cnt.get)
            if cnt[col] >= 4:
                res.append((float(b[1]), col, float(b[0])))
        return res

    def tl_red(self, img, P, out):
        """(호환) 적/황색 신호까지의 거리 y, 없으면 None."""
        r = [y for y, c, _ in self.tl_detect(img, P, out) if c != "green"]
        return min(r) if r else None

    # ---------------------------------------------------------------- main
    def __call__(self, route_xy, junc, v, out, steer, thr, brk, img=None, P=None, T=None, t=0.0):
        base = route_xy[route_xy[:, 1] > -2.0]
        notes = []
        if len(base) < 3:
            self.state = "no-path"
            return steer, thr, brk
        trk = self._track(T, t, out) if T is not None else [{} for _ in out["boxes"]]
        R_wl = None
        if T is not None:                              # world 속도 → lidar 좌표 회전 (x 우, y 전방)
            yaw = math.atan2(T[1, 0], T[0, 0])
            c, sn = math.cos(yaw), math.sin(yaw)
            R_wl = np.array([[-sn, c], [c, sn]])      # world(x,y) → (lidar x = 오른쪽 = CARLA 차량 +y, lidar y = 전방)
        s_ego0, _ = self._along(base, np.zeros(2))
        objs = []                                      # dict(name, gap, d, hw, ln, tr, vl[lidar 속도])
        for b, name, tr in zip(out["boxes"], out["names"], trk):
            if name not in self.OBST or b[1] < -8.0 or b[1] > 70.0:
                continue
            s, d = self._along(base, np.asarray(b[:2], np.float64))
            vl = R_wl @ tr["vel"] if (R_wl is not None and "vel" in tr) else np.zeros(2)
            objs.append(dict(name=name, gap=s - s_ego0 - max(b[3], b[4]) / 2, d=d, hw=min(b[3], b[4]) / 2,
                             ln=max(b[3], b[4]), tr=tr, vl=vl, xy=np.asarray(b[:2], np.float64)))

        # 1) 회피(nudge): 정지 장애물 묶음(공사 콘 여러 개 등) 전체를 피하는 왼쪽 오프셋
        tgt = 0.0
        if self.nudge_obj is not None:               # 진행 중 회피 유지: 묶음의 가장 먼 장애물(world)을 5 m 지날 때까지
            import calib
            pw, ln_n = self.nudge_obj
            y = calib.carla_to_lidar(T, [[pw[0], pw[1], 0.0]])[0][1] if T is not None else -99
            if y > -(ln_n / 2 + 5.0):
                tgt = self.off_tgt
            else:
                self.nudge_obj = None
        if self.nudge_obj is None:
            def static(o):
                tr = o["tr"]
                return tr.get("t", 0) - tr.get("t0", 0) > 1.0 and tr.get("v", 9) < 0.7
            lane = [o for o in objs if -o["ln"] < o["gap"] < 40.0 and abs(o["d"]) < self.half_w + o["hw"] + 0.3]
            lane.sort(key=lambda o: o["gap"])
            def parked(o):                             # 차로 중앙에 선 차량은 대기 행렬(신호·정체)일 가능성 → 회피 안 함
                return o["name"] not in ("car", "van", "truck") or o["d"] > 0.5
            near_junc = bool(junc[:min(len(junc), 50)].any())   # 앞 ~50 m 안 교차로: 회피 금지
            if lane and lane[0]["name"] in self.NUDGE_OK and static(lane[0]) and parked(lane[0]) and not near_junc:
                g0 = lane[0]["gap"]
                # 첫 장애물부터 15 m 안의 정지 장애물들을 한 묶음으로 (테이퍼된 콘 등)
                grp = [o for o in objs if g0 - 1 <= o["gap"] <= g0 + 15.0 and o["name"] in self.NUDGE_OK and static(o)
                       and abs(o["d"]) < 3.5]
                need = min(o["d"] - (self.half_w + o["hw"] + 0.5) for o in grp)
                ids = {o["tr"].get("id") for o in grp}
                far = max(grp, key=lambda o: o["gap"])
                lo, hi = g0 - 10.0, far["gap"] + far["ln"] + 25.0
                clash = [o for o in objs if o["tr"].get("id") not in ids and lo < o["gap"] < hi
                         and abs(o["d"] - need) < self.half_w + o["hw"] + 0.5]
                if need < -3.4:
                    notes.append("nudge-too-wide")
                elif clash:
                    notes.append(f"nudge-blocked({clash[0]['name']})")
                else:
                    tgt, self.nudge_obj = min(need, 0.0), (far["tr"]["p"], far["ln"])
        self.off_tgt = tgt
        step = 0.2 * max(v, 1.0) * 0.1               # 진행 1 m 당 0.2 m 횡이동 (호출 주기 ~0.1 s)
        self.off += float(np.clip(tgt - self.off, -step, step))
        path = self._shift(base, self.off)
        nudging = abs(self.off) > 0.2 or abs(tgt) > 0.2
        if nudging:
            notes.append(f"nudge({self.off:+.1f}m)")

        # 2) 차선 유지 (pure pursuit, B2D PID 와 같은 정규화: 각도[deg]/90)
        look = max(4.0, 0.6 * v + 3.0)
        s_cum = np.r_[0, np.cumsum(np.hypot(*np.diff(path, axis=0).T))]
        s_ego, cte = self._along(path, np.zeros(2))
        tp = path[min(int(np.searchsorted(s_cum, s_ego + look)), len(path) - 1)]
        a_route = math.degrees(math.atan2(tp[0], tp[1]))
        a_plan = 0.0
        if "plan_spat" in out and len(out["plan_spat"]) >= 2:
            pa = out["plan_spat"][1]
            a_plan = math.degrees(math.atan2(pa[0], pa[1]))
        w = float(np.clip(0.25 + (abs(cte) - 0.3) / 0.6 + (abs(a_plan - a_route) - 6.0) / 15.0, 0.25, 1.0))
        if nudging or v > 10.0:                      # 고속(> 36 km/h)은 학습 분포 밖이라 경로 추종 우선
            w = 1.0
        steer = (1 - w) * steer + w * float(np.clip(1.3 * a_route / 90.0, -1, 1))
        if 0.5 < w < 1.0:
            notes.append(f"lk{w:.1f}")

        # 3) 목표 속도 (모델 속도 대신): 순항 → 곡선·선행객체·신호·회피 제약으로 낮춤
        a_dec = 3.5
        v_t = min(self.cruise, self.vmax)
        ahead = (s_cum > s_ego) & (s_cum < s_ego + 80.0)
        pts, ss = path[ahead], s_cum[ahead] - s_ego
        if len(pts) >= 5:
            hd = np.unwrap(np.arctan2(np.diff(pts[:, 0]), np.diff(pts[:, 1])))
            ds = np.maximum(np.diff(ss), 1e-3)
            k = np.abs(np.gradient(hd)) / ds
            k = np.convolve(k, np.ones(5) / 5, mode="same")
            vc = np.sqrt(self.a_lat / np.maximum(k, 1e-4))
            vlim = np.sqrt(vc ** 2 + 2 * a_dec * ss[:-1])
            if vlim.min() < v_t:
                v_t = float(vlim.min())
                notes.append(f"curve({v_t * 3.6:.0f})")
        if nudging:
            v_t = min(v_t, 8.3)
        # 보행자 구역: 카메라 HiP-AD 의 보행자 검출 거리(~30 m)로는 고속 정지거리를 못 덮으므로 근처에 VRU 가 보이면 감속
        for o in objs:
            if o["name"] in ("pedestrian", "bicycle", "traffic_cone") and 0 < o["gap"] < 40.0 and abs(o["d"]) < 6.0:
                lim = 5.6 if (o["gap"] < 20.0 and abs(o["d"]) < 4.0) else 8.3
                if lim < v_t:
                    v_t = lim
                    notes.append(f"vru({o['name']})")

        # 4) 객체: 통로 안(보행자·자전거는 2 s 이동 예측 포함) → 추종 속도 / AEB
        d_stop = 3.0 + 0.6 * v + v * v / (2 * 6.0)
        blocked = False
        for o in sorted(objs, key=lambda o: o["gap"]):
            margin = self.half_w + o["hw"] + (0.6 if o["name"] in ("pedestrian", "bicycle") else 0.2)
            ds_ = [abs(o["d"] - self.off)]
            if o["name"] in ("pedestrian", "bicycle", "others") and o["tr"].get("v", 0) > 0.4:
                for tau in (0.5, 1.0, 1.5, 2.0):     # 이동 예측: 통로로 들어오는지
                    q = o["xy"] + o["vl"] * tau
                    ds_.append(abs(self._along(path, q)[1]))
            inside = min(ds_) < margin
            # 측후방: ego 옆(앞뒤 ±4 m)에서 1.2 m 이내로 붙는 보행자·자전거 → 정지
            side = o["name"] in ("pedestrian", "bicycle") and -4.0 < o["xy"][1] < 4.0 and \
                abs(o["xy"][0]) < self.half_w + 1.2
            if side:
                thr, brk, blocked = 0.0, 1.0, True
                notes.append(f"SIDE({o['name']})")
                v_t = 0.0
                break
            if not inside or o["gap"] < -o["ln"]:
                continue
            if o["gap"] < d_stop:
                v_t, blocked = 0.0, True
                notes.append(f"AEB({o['name']} {o['gap']:.0f}m)")
                break
            v_follow = math.sqrt(max(0.0, 2 * a_dec * (o["gap"] - 6.0)))
            if v_follow < v_t:
                v_t, blocked = v_follow, True
                notes.append(f"follow({o['name']} {o['gap']:.0f}m)")

        # 5) 신호: HD 맵(경로상 신호 정지선; 없으면 신호 교차로 진입점) + HiP-AD 신호등 색
        #    색을 모르는 채 다가갈 때는 가시 거리(D_VIS)에서 정지 가능한 속도까지 미리 줄인다.
        #    적·황색 → 정지선 정지(녹색을 볼 때까지 래치), 녹색 → 제한 없음, 황색은 편안히(4.5 m/s²) 못 서면 통과.
        d_line = None
        jn = np.asarray(junc)
        i_e = int(np.argmin(np.hypot(route_xy[:, 0], route_xy[:, 1])))
        if jn[i_e] == 2:                               # 신호 교차로 안: 다음 신호만 보며, '정지선 지남' 표시 해제
            self.after_line = False
        else:
            nxt = np.flatnonzero(jn[i_e:] >= 2)        # 정지선(3)이 있으면 그것, 없으면 신호 교차로 진입점(2)
            if len(nxt):
                i_s = i_e + nxt[0]
                s_all = np.r_[0, np.cumsum(np.hypot(*np.diff(route_xy, axis=0).T))]
                if jn[i_s] == 3:
                    d_line = float(s_all[i_s] - s_all[i_e]) - self.FRONT          # 앞 범퍼 → 정지선
                    if d_line < -0.5:
                        self.after_line = True
                elif not self.after_line:              # 정지선 표시 없는 신호 교차로: 진입점 1 m 앞
                    d_line = float(s_all[i_s] - s_all[i_e]) - self.FRONT - 1.0
        if d_line is not None and d_line < 70.0:
            dets = self.tl_detect(img, P, out) if (img is not None and P is not None) else []
            for ty, col, tx in sorted(dets):           # 가장 가까운 신호의 색
                self.tl_mem = (col, t)
                notes.append(f"tl[{col[0]}@{tx:+.0f},{ty:.0f}]")
                break
            col, t_seen = self.tl_mem
            # 적·황 래치: 정지선 25 m 안에서는 녹색을 실제로 볼 때까지 유지 (정지 대기 중 검출이 끊겨도 진입 안 함, 최대 90 s)
            if col in ("red", "yellow") and d_line < 25.0 and t - t_seen < 90.0:
                pass
            elif col is not None and t - t_seen > 1.0:
                col = None
            if col == "yellow" and v * v / (2 * 4.5) > d_line:
                col = "green"                          # 황색: 못 서면 통과
                notes.append("YEL-go")
            if col == "red" and d_line < -0.5 and v > 3.0:   # 달리던 중 이미 정지선을 넘음 → 교차로 안에 서지 않고 통과
                col = "green"
                notes.append("RED-passed")
            if col in ("red", "yellow"):
                v_s = math.sqrt(max(0.0, 2 * a_dec * max(d_line, 0.0)))
                v_t = min(v_t, v_s if d_line > 0.8 else 0.0)
                notes.append(f"RED({d_line:.0f}m)" if col == "red" else f"RED-yel({d_line:.0f}m)")
            elif col == "green":
                notes.append(f"GREEN({d_line:.0f}m)")
            else:                                      # 색 모름: 가시 거리에서 정지 가능하도록 접근 속도 제한
                if d_line > self.D_VIS:
                    v_vis = math.sqrt(2 * a_dec * (self.D_VIS - 1.0))
                    v_c = math.sqrt(v_vis ** 2 + 2 * a_dec * (d_line - self.D_VIS))
                    self.unk_t0 = None
                elif d_line > 1.0:
                    v_c = math.sqrt(2 * a_dec * (d_line - 1.0)) + 0.5
                    self.unk_t0 = None
                else:                                  # 정지선에서도 색 모름: 정지 후 4 s 기다렸다 서행 진입
                    if self.unk_t0 is None and v < 0.3:
                        self.unk_t0 = t
                    v_c = 3.0 if (self.unk_t0 is not None and t - self.unk_t0 > 4.0) else 0.0
                if v_c < v_t:
                    v_t = v_c
                    notes.append(f"sig?({d_line:.0f}m)")
        else:
            self.tl_mem = (None, -1e9)

        # 6) 속도 제어 (P): v_t → throttle/brake
        err = v_t - v
        if v_t < 0.3 and v < 1.0:
            thr, brk = 0.0, 1.0
        elif err >= 0:
            thr, brk = float(np.clip(0.25 + 0.12 * err, 0.0, 0.6 if v < 4.0 else 1.0)), 0.0   # 출발 시 급가속 방지
        else:
            thr, brk = 0.0, float(np.clip(-0.12 * err, 0.0, 1.0)) if err < -1.0 else 0.0
        if any(n.startswith(("AEB", "SIDE")) for n in notes):
            thr, brk = 0.0, 1.0
        self.v_t = v_t
        notes.insert(0, f"v*={v_t * 3.6:.0f}km/h")
        self.state = " ".join(notes)
        return float(np.clip(steer, -1, 1)), thr, brk
