#!/usr/bin/env python3
"""지도 레이어 관리: 교내(campus) 레이어와 지하주차장 층(B1, B2, B3) 레이어 중 필요한 것만 합쳐 /map/vector_map 으로 낸다.
  - ego 가 교내에 있고 목표도 교내 → campus 만
  - ego 나 목표가 주차장 n 층 → campus + B1..Bn (아래층은 위층 경사로를 지나야 닿으므로 위층들도 포함)
  층 판정: layers.yaml 의 층 범위(parking_lot 다각형 + 2 m)와 높이 범위(z_min..z_max; 평지 CARLA 지도는 높이 없음 → 범위만)
교체 시점(경로가 깔린 채 lanelet 이 사라지지 않게):
  - 경로가 없거나(UNSET) 도착(ARRIVED) 상태로 3 s 지나면 → ego 위치 기준 레이어로
  - /sv/set_route_points (AD API SetRoutePoints 와 같은 형식) 로 경로 요청 → 목표 층까지 먼저 싣고 3 s 뒤 /api/routing/set_route_points 호출
  - rviz 2D Goal(/planning/mission_planning/goal) 이 안 실린 층이면 → 싣고 같은 목표로 경로 재요청
교체 방법: 합친 osm 을 /tmp/sv_layers/ 에 쓰고 autoware_lanelet2_map_loader 를 하나 더 띄워 /map/vector_map 발행(이전 것은 종료).
  처음 지도는 런치의 lanelet2_map_file:=layers/campus.osm.
발행: /sv/map_layer (지금 실린 레이어, 예 "campus+B1"), /sv/ego_layer (ego 가 있는 곳: campus / B1 ...)
  python ros/map_layer_manager.py --ros-args -p map_path:=/root/autoware_data/maps/Kookmin_campus_parking [-p use_sim_time:=true]"""
import os, re, math, subprocess, threading, time, yaml, xml.etree.ElementTree as ET
import rclpy
from rclpy.node import Node
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.qos import QoSProfile, DurabilityPolicy
from std_msgs.msg import String
from nav_msgs.msg import Odometry
from geometry_msgs.msg import PoseStamped
from autoware_adapi_v1_msgs.msg import RouteState
from autoware_adapi_v1_msgs.srv import SetRoutePoints
from autoware_planning_msgs.msg import LaneletRoute
import numpy as np
from shapely.geometry import Point, Polygon

OUT = "/tmp/sv_layers"


class LayerManager(Node):
    def __init__(self):
        super().__init__("map_layer_manager")
        self.D = self.declare_parameter("map_path", "").value.rstrip("/") + "/layers/"
        self.info = yaml.safe_load(open(self.D + "layers.yaml"))
        self.floors = [dict(f, poly=Polygon(f["footprint"]).buffer(2.0)) for f in self.info["floors"] if f.get("footprint")]
        self.active = ["campus"]; self.goal_floor = None; self.goal_xy = None; self.hold_until = 0.0; self.ego = "campus"; self.route = RouteState.UNSET; self.idle_since = time.time(); self.proc = None; self.lock = threading.Lock(); self.active_key = (["campus"], None)
        cg = ReentrantCallbackGroup(); lat = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub_layer = self.create_publisher(String, "/sv/map_layer", lat); self.pub_ego = self.create_publisher(String, "/sv/ego_layer", lat)
        self.create_subscription(Odometry, "/localization/kinematic_state", self.odom, 1, callback_group=cg)
        self.create_subscription(RouteState, "/api/routing/state", self.route_cb, lat, callback_group=cg)
        self.create_subscription(PoseStamped, "/planning/mission_planning/goal", self.rviz_goal, 1, callback_group=cg)
        self.cli = self.create_client(SetRoutePoints, "/api/routing/set_route_points", callback_group=cg)
        self.create_service(SetRoutePoints, "/sv/set_route_points", self.srv_route, callback_group=cg)
        self.create_timer(1.0, self.tick, callback_group=cg)
        self.load_lanelets(); self.route_ids = []; self.load_topology(); self.legs = []; self.leg_i = 0
        from autoware_adapi_v1_msgs.srv import ChangeOperationMode, ClearRoute
        self.cli_auto = self.create_client(ChangeOperationMode, "/api/operation_mode/change_to_autonomous", callback_group=cg)
        self.cli_clear = self.create_client(ClearRoute, "/api/routing/clear_route", callback_group=cg)
        self.pub_prog = self.create_publisher(String, "/sv/route_progress", lat)
        self.declare_parameter("psim_fix_z", False)
        from geometry_msgs.msg import PoseWithCovarianceStamped
        self.pub_init = self.create_publisher(PoseWithCovarianceStamped, "/initialpose", 1)
        from autoware_map_msgs.msg import LaneletMapBin
        self.map_count = 0                                       # 새 지도가 실제로 퍼졌는지 확인용 (경로를 지도보다 먼저 주면 planner 가 멈춤)
        self.create_subscription(LaneletMapBin, "/map/vector_map", self._map_cb, lat, callback_group=cg)
        self.create_subscription(LaneletRoute, "/planning/mission_planning/route", self.route_msg, lat, callback_group=cg)
        os.makedirs(OUT, exist_ok=True)
        self.pub_layer.publish(String(data="campus")); self.pub_ego.publish(String(data="campus"))
        self.get_logger().info(f"층 {[f['name'] for f in self.floors]} (대기 {self.info.get('pending', [])}); 시작 레이어 campus")

    def load_lanelets(self):
        """lanelet id → (층, 중심선 점들). 경로가 있으면 ego 가 지나는 경로 lanelet 의 층으로 판정 (겹친 층 구분)"""
        self.ll = {}
        for L, f in self.info["files"].items():
            R = ET.parse(self.D + f).getroot(); tag = lambda e, k: next((t.get("v") for t in e.findall("tag") if t.get("k") == k), None)
            N = {n.get("id"): (float(tag(n, "local_x") or "nan"), float(tag(n, "local_y") or "nan")) for n in R.findall("node")}
            W = {w.get("id"): [x.get("ref") for x in w.findall("nd")] for w in R.findall("way")}
            for r in R.findall("relation"):
                if tag(r, "type") != "lanelet": continue
                b = {m.get("role"): m.get("ref") for m in r.findall("member")}
                try: P = np.array([N[i] for i in W[b["left"]] + W[b["right"]]])
                except KeyError: continue
                if np.isnan(P).any(): continue
                self.ll[int(r.get("id"))] = (L, P)
        self.get_logger().info(f"lanelet {len(self.ll)} 개 층 정보 (교내 노드는 local 좌표 없으면 제외)")
    def load_topology(self):
        """층마다 부모(진입 첫 lanelet 시작 노드를 공유하는 다른 레이어)와 경사로 접합 자세들.
        down_pre: 부모 쪽 접합 10 m 전, down_post: 층 진입 25 m 안 / up_pre: 층 진출 시작 5 m (진출로 끝은 교내 도로와 겹칠 수 있음), up_post: 부모 쪽 접합 12 m 뒤"""
        tagf = lambda e, k: next((t.get("v") for t in e.findall("tag") if t.get("k") == k), None)
        data = {}
        for L, f in self.info["files"].items():
            R = ET.parse(self.D + f).getroot()
            N = {n.get("id"): n for n in R.findall("node")}; W = {w.get("id"): [x.get("ref") for x in w.findall("nd")] for w in R.findall("way")}
            lls = {}
            for r in R.findall("relation"):
                if tagf(r, "type") != "lanelet": continue
                b = {m.get("role"): m.get("ref") for m in r.findall("member")}
                if b.get("left") in W and b.get("right") in W: lls[(tagf(r, "name") or "") + "#" + r.get("id")] = (W[b["left"]], W[b["right"]])   # 이름 중복(분할된 r5_bwd_a 등) 대비 id 포함
            data[L] = (N, lls)
        def xy(N, i):
            n = N[i]; lx = tagf(n, "local_x")
            if lx is not None: return np.array([float(lx), float(tagf(n, "local_y")), float(tagf(n, "ele") or 0)])
            import lanelet2
            from lanelet2.projection import UtmProjector
            from lanelet2.io import Origin
            p = UtmProjector(Origin(37.611848630, 126.995243132)).forward(lanelet2.core.GPSPoint(float(n.get("lat")), float(n.get("lon")), 0))
            return np.array([p.x, p.y, float(tagf(n, "ele") or 0)])
        def chain_centre(L, names):
            N, lls = data[L]; C = []
            for nm in names:
                l, r = lls[nm]; A = np.array([xy(N, i) for i in l]); B = np.array([xy(N, i) for i in r])
                def rs(P, n=40):                                  # 호 길이로 같은 점 수로 다시 뽑아 좌·우 평균
                    s_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1))]; u = np.linspace(0, s_[-1], n)
                    return np.array([np.interp(u, s_, P[:, k]) for k in range(3)]).T
                c = (rs(A) + rs(B)) / 2
                C += list(c if not C else c[1:])
            return np.array(C)
        def at(C, s_from_start=None, s_from_end=None):
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C[:, :2], axis=0), axis=1))]
            q = s_from_start if s_from_start is not None else s[-1] - s_from_end; q = float(np.clip(q, 0.5, s[-1] - 0.5))
            i = int(np.clip(np.searchsorted(s, q), 1, len(C) - 1)); u = (q - s[i - 1]) / max(s[i] - s[i - 1], 1e-6)
            p = C[i - 1] + u * (C[i] - C[i - 1]); h = math.atan2(*(C[i, :2] - C[i - 1, :2])[::-1]); return (float(p[0]), float(p[1]), float(p[2]), h)
        def succ_chain(L, start_nodes, length=25.0):
            """레이어 L 에서 (좌,우) 시작 노드를 공유하는 lanelet 부터 이어지는 중심선"""
            N, lls = data[L]; out = []; cur = start_nodes; tot = 0
            for _ in range(10):
                nxt = [nm for nm, (l, r) in lls.items() if (l[0], r[0]) == cur]
                if not nxt: break
                nm = sorted(nxt)[0]; c = chain_centre(L, [nm]); out += list(c if not out else c[1:]); tot += np.linalg.norm(np.diff(c[:, :2], axis=0), axis=1).sum()
                l, r = lls[nm]; cur = (l[-1], r[-1])
                if tot > length: break
            return np.array(out)
        def pred_chain(L, end_nodes, length=60.0):
            N, lls = data[L]; out = []; cur = end_nodes; tot = 0
            for _ in range(10):
                prv = [nm for nm, (l, r) in lls.items() if (l[-1], r[-1]) == cur]
                if not prv: break
                nm = sorted(prv)[0]; c = chain_centre(L, [nm]); out = list(c) + (out[1:] if out else []); tot += np.linalg.norm(np.diff(c[:, :2], axis=0), axis=1).sum()
                l, r = lls[nm]; cur = (l[0], r[0])
                if tot > length: break
            return np.array(out)
        key = lambda k: int(re.sub(r"\D", "", k.split("#")[0].rsplit("_", 1)[-1]) or 0)
        self.out_starts = []
        for L, (N, lls) in data.items():
            for k, (l, r) in lls.items():
                if "_out_" in k: self.out_starts.append(tuple(xy(N, l[0])))            # (x, y, 바닥 z)
        self.parent, self.J = {}, {}; self.pre_chains = {}
        for f in self.floors:
            F = f["name"]; N, lls = data[F]
            en = sorted([k for k in lls if k.startswith(F + "_entry_")], key=key); ex = sorted([k for k in lls if k.startswith(F + "_exit_")], key=key)
            s_nodes = (lls[en[0]][0][0], lls[en[0]][1][0]); e_nodes = (lls[ex[-1]][0][-1], lls[ex[-1]][1][-1])
            par = next((L for L in data if L != F and any((l[-1], r[-1]) == s_nodes for l, r in data[L][1].values())), "campus")
            self.parent[F] = par
            Ce, Cx = chain_centre(F, en), chain_centre(F, ex)
            pre_d, post_u = pred_chain(par, s_nodes), succ_chain(par, e_nodes)
            self.J[F] = dict(down_pre=at(pre_d, s_from_end=10.0) if len(pre_d) > 1 else at(Ce, s_from_start=1.0), down_post=at(Ce, s_from_start=25.0),
                             up_pre=at(Cx, s_from_start=5.0), up_post=at(post_u, s_from_start=12.0) if len(post_u) > 1 else at(Cx, s_from_end=1.0))
            if len(pre_d) > 1: self.pre_chains[self.J[F]["down_pre"]] = (pre_d, at)     # 목표가 다른 층 경로 lanelet 과 겹치면 뒤로 물릴 때 씀
        self.get_logger().info("층 연결: " + ", ".join(f"{F}←{p}" for F, p in self.parent.items()))
    def in_stall(self, p):
        return any(math.hypot(p.x - x, p.y - y) < 3.0 for x, y, _ in self.out_starts)
    def floor_path(self, a_, b_):
        up = lambda f: [f] + (up(self.parent[f]) if f != "campus" else [])
        A, B = up(a_), up(b_); common = next(x for x in A if x in B)
        return A[:A.index(common) + 1] + list(reversed(B[:B.index(common)]))
    def legs_for(self, ego, goal_floor, goal_pose):
        """[(레이어 목록, 목표 (x,y,z,yaw) 또는 None=최종 목표, 설명)]"""
        L = lambda f: ["campus"] if f == "campus" else ([f] if self.parent.get(f) != "campus" else ["campus", f])
        uniq = lambda xs: sorted(set(xs), key=lambda k: (k != "campus", k))
        path = self.floor_path(ego, goal_floor); legs = []
        for x, y in zip(path[:-1], path[1:]):
            if self.parent.get(y) == x: pre, post = self.J[y]["down_pre"], self.J[y]["down_post"]           # x → 아래층 y
            else: pre, post = self.J[x]["up_pre"], self.J[x]["up_post"]                                     # x → 위층 y
            legs.append((uniq(L(x)), pre, f"{x} 안에서 경사로 앞까지")); legs.append((uniq(L(x) + L(y)), post, f"{x}→{y} 경사로 통과"))
        legs.append((uniq(L(goal_floor)), None, f"{goal_floor} 목표까지"))
        if len(legs) > 1 and legs[0][0] == legs[1][0] and False: legs.pop(0)
        return legs

    def route_msg(self, m):
        ids = [p.id for sg in m.segments for p in sg.primitives]
        if ids: self.route_ids = ids                            # 경로 지움(빈 경로)은 무시: behavior_path_planner 는 이전 경로를 계속 들고 있음
    def floor_on_route(self, x, y):
        best = None
        for i in self.route_ids:
            if i not in self.ll: continue
            L, P = self.ll[i]; d = float(np.min(np.hypot(P[:, 0] - x, P[:, 1] - y)))
            if best is None or d < best[0]: best = (d, L)
        return best[1] if best and best[0] < 4.0 else None

    # ---------- 판정 ----------
    def floor_at(self, x, y, z, prev=None):
        """층 판정: 평면 범위로 후보 → 하나면 그 층, 없으면 교내, 여러 층이 겹치면(같은 구조의 층) 이전 층·마지막 도착 목표 층 유지,
        그것도 아니면 높이 범위. (psim 은 겹친 층에서 높이를 위층 lanelet 에서 가져와 z 만으로는 틀림)"""
        cand = [f for f in self.floors if f["poly"].contains(Point(x, y))]
        if not cand: return "campus"
        if len(cand) == 1: return cand[0]["name"]
        names = [f["name"] for f in cand]
        for k in (prev, self.goal_floor):
            if k in names: return k
        zc = [f["name"] for f in cand if f["z_min"] is not None and f["z_min"] <= z <= f["z_max"]]
        return zc[0] if zc else names[0]
    def want(self, *places):
        lv = max([int(p[1]) for p in places if p != "campus"], default=0)
        return ["campus"] + [f["name"] for f in sorted(self.floors, key=lambda f: f["level"]) if f["level"] <= lv]

    # ---------- 콜백 ----------
    def odom(self, m):
        p = m.pose.pose.position; self.ego_xyz = (p.x, p.y, p.z); self.ego_q = m.pose.pose.orientation
        if abs(m.twist.twist.linear.x) > 0.05: self.moving_at = time.time()
        if self.legs: return                                   # 구간 주행 중에는 구간 정보로 층을 정함
        e = None
        if self.route_ids and self.route not in (RouteState.UNSET,):
            e = self.floor_on_route(p.x, p.y)
            if e is not None and e != "campus" and not any(f["poly"].contains(Point(p.x, p.y)) for f in self.floors if f["name"] == e): e = None
        if e is None: e = self.floor_at(p.x, p.y, p.z, self.ego)
        if e != self.ego:
            self.ego = e; self.pub_ego.publish(String(data=e)); self.get_logger().info(f"ego 위치 레이어 → {e} ({p.x:.1f},{p.y:.1f},{p.z:.1f})")
    def route_cb(self, m):
        if m.state == self.route: return
        self.route = m.state; self.idle_since = time.time()
        if m.state == RouteState.ARRIVED and self.legs and not getattr(self, "leg_busy", False): self.advance()
    def advance(self):
        if True:
            fl = self.leg_floor[self.leg_i]
            if fl != self.ego: self.ego = fl; self.pub_ego.publish(String(data=fl))
            if self.leg_i + 1 < len(self.legs):
                self.leg_i += 1; self.leg_busy = True; threading.Thread(target=self.run_leg, daemon=True).start()
            else:
                self.get_logger().info(f"최종 도착 ({self.ego})"); self.pub_prog.publish(String(data=f"done {len(self.legs)}/{len(self.legs)}")); self.legs = []
    def tick(self):
        if self.legs and not getattr(self, "leg_busy", False):   # 중간 구간: 목표 6 m 안에서 5 s 정지하면 도착으로 침 (경사로 끝에서 ARRIVED 가 안 뜨는 경우)
            pose = self.legs[self.leg_i][1]; e = getattr(self, "ego_xyz", None)
            if pose is not None and e is not None and math.hypot(e[0] - pose[0], e[1] - pose[1]) < 6.0 \
                    and time.time() - getattr(self, "moving_at", 0) > 5.0 and time.time() - getattr(self, "leg_t0", 0) > 10.0:
                self.get_logger().info(f"구간 {self.leg_i + 1} 목표 근처 정지 → 도착 처리"); self.advance()
        if self.legs or time.time() < self.hold_until: return
        if self.route in (RouteState.UNSET, RouteState.ARRIVED) and time.time() - self.idle_since > 3.0:
            w = ["campus"] if self.ego == "campus" else (["campus", self.ego] if self.parent.get(self.ego) == "campus" else [self.ego])
            if (w, tuple(getattr(self, "keep_hist", ())) or None) != getattr(self, "active_key", None) and not getattr(self, "idle_busy", False):
                def _idle(w=w):
                    from autoware_adapi_v1_msgs.srv import ClearRoute as _CR
                    self.idle_busy = True
                    try:
                        if self.route == RouteState.ARRIVED: self.call(self.cli_clear, _CR.Request()); time.sleep(1.0)   # 도착 경로도 지운 뒤 교체
                        self.switch(w, "경로 없음/도착 → ego 가 있는 층만", tuple(getattr(self, "keep_hist", ())) or None)
                    finally: self.idle_busy = False
                threading.Thread(target=_idle, daemon=True).start()
    def _map_cb(self, m): self.map_count += 1
    def call(self, cli, req, timeout=20.0):
        if not cli.wait_for_service(timeout_sec=5.0): return None
        fut = cli.call_async(req); t0 = time.time()
        while not fut.done() and time.time() - t0 < timeout: time.sleep(0.05)
        return fut.result() if fut.done() else None
    def run_leg(self):
        """현재 구간: 레이어 교체 → 경로 요청 (→ 자율 주행 유지)"""
        self.leg_busy = True
        try: return self._run_leg()
        finally: self.leg_busy = False; self.leg_t0 = time.time()
    def _run_leg(self):
        layers, pose, why = self.legs[self.leg_i]
        self.hold_until = time.time() + 30.0
        dn = None                                               # 차가 주차면에 있으면 그 칸 출차 lanelet 만 남김
        e = getattr(self, "ego_xyz", None)
        # behavior_path_planner 는 이전 경로를 계속 들고 있어, 그 경로의 lanelet 이 새 지도에 없으면 죽는다 →
        # 한 번 출발에 쓴 칸의 출차 lanelet 은 이후 모든 지도에 남긴다
        if not hasattr(self, "keep_hist"): self.keep_hist = []
        if e is not None and self.in_stall(type("P", (), dict(x=e[0], y=e[1]))):
            k = (round(e[0], 0), round(e[1], 0))
            if all(math.hypot(k[0] - a, k[1] - b) > 3.0 for a, b in self.keep_hist): self.keep_hist.append(k)
        fg = getattr(self, "final_goal", None)                 # 최종 목표가 전에 출발한 칸이면 그 칸 출차 lanelet 은 빼야 목표가 거기 붙지 않음
        if fg is not None: self.keep_hist = [k for k in self.keep_hist if math.hypot(k[0] - fg.position.x, k[1] - fg.position.y) > 4.0 or (e is not None and math.hypot(k[0] - e[0], k[1] - e[1]) < 3.0)]
        dn = tuple(self.keep_hist) or None
        from autoware_adapi_v1_msgs.srv import ClearRoute as _CR
        if (layers, dn) != getattr(self, "active_key", None):
            # 지도 교체 전에 경로부터 지운다: 이전 경로의 lanelet(예: 출차 lanelet)이 새 지도에 없으면 behavior_path_planner 가 죽음 (2026-11-27)
            self.call(self.cli_clear, _CR.Request()); time.sleep(1.0)
            c0 = self.map_count; t0 = time.time()
            self.switch(layers, f"구간 {self.leg_i + 1}/{len(self.legs)}: {why}", dn)
            while self.map_count == c0 and time.time() - t0 < 90.0: time.sleep(0.2)
            self.get_logger().info(f"새 지도 수신 {time.time() - t0:.1f} s" if self.map_count > c0 else "새 지도 수신 확인 실패 (90 s)")
            time.sleep(4.0)                                      # 각 planner 가 지도를 처리할 시간
        pose = self.clear_goal(pose, layers)
        q = SetRoutePoints.Request(); q.header.frame_id = "map"; q.option.allow_goal_modification = False
        if pose is None: q.goal = self.final_goal
        else:
            q.goal.position.x, q.goal.position.y, q.goal.position.z = pose[0], pose[1], pose[2]
            q.goal.orientation.z, q.goal.orientation.w = math.sin(pose[3] / 2), math.cos(pose[3] / 2)
        from autoware_adapi_v1_msgs.srv import ClearRoute, ChangeOperationMode
        r = None
        for _ in range(3):
            self.call(self.cli_clear, ClearRoute.Request()); r = self.call(self.cli, q)
            if r is not None and r.status.success: break
            time.sleep(2.0)
        msg = f"구간 {self.leg_i + 1}/{len(self.legs)} ({why}; 목표 {tuple(round(v, 2) for v in pose) if pose else '최종'}) 경로 {'OK' if r is not None and r.status.success else '실패: ' + (r.status.message if r else '응답 없음')}"
        self.get_logger().info(msg); self.pub_prog.publish(String(data=msg))
        if r is not None and r.status.success:
            # 새 경로가 잡힌 뒤에는 이전 경로 때문에 남겨 둔 다른 층 lanelet 을 뺀 지도로 다시 싣는다 (층이 같은 배치로 겹쳐,
            # 남겨 둔 아래·위층 lanelet 이 지금 층 차선과 포개지면 경로·높이가 그쪽으로 붙어 차가 멈춤: 2026-11-27 B3→교내)
            time.sleep(3.0)
            if set(map(str, self.route_ids)) - self.layer_ids(layers):
                pass                                                # 새 경로 자체가 다른 레이어 lanelet 을 쓰면(경사로 통과) 그대로
            elif getattr(self, "loaded_extra", set()) - set(map(str, self.route_ids)):
                c0 = self.map_count; self.switch(layers, f"구간 {self.leg_i + 1}/{len(self.legs)}: 이전 경로 lanelet 정리", dn, force=True)
                t0 = time.time()
                while self.map_count == c0 and time.time() - t0 < 60.0: time.sleep(0.2)
        if self.leg_i > 0 and r is not None and r.status.success:     # 구간 사이 정지 후 다시 자율 주행
            for _ in range(6):
                time.sleep(3.0); a = self.call(self.cli_auto, ChangeOperationMode.Request())
                if a is not None and a.status.success: break
        return r
    def clear_goal(self, pose, layers):
        """층이 같은 배치로 겹쳐 있어(경사로 위치도 층마다 같음) '경사로 앞' 목표가 이전 구간 경로에서 남겨 둔 다른 층 lanelet
        (behavior_path_planner 보호용) 바로 위에 올 수 있다 → mission_planner 가 목표를 그 lanelet 에 붙여 '경로 없음'.
        그러면 접근 차로를 따라 2 m 씩 뒤로 물려 다른 층 경로 lanelet 에서 3.5 m 넘게 떨어진 곳을 목표로 (2026-11-27, 교내→B3)."""
        if pose is None or pose not in getattr(self, "pre_chains", {}): return pose
        other = [self.ll[i][1] for i in getattr(self, "route_ids", []) if i in self.ll and self.ll[i][0] not in layers]
        if not other: return pose
        P = np.vstack(other)[:, :2]; C, at = self.pre_chains[pose]; L = float(np.linalg.norm(np.diff(C[:, :2], axis=0), axis=1).sum())
        near = lambda q: float(np.min(np.hypot(P[:, 0] - q[0], P[:, 1] - q[1])))
        if near(pose) > 3.5: return pose
        for back in np.arange(12.0, L - 1.0, 2.0):
            q = at(C, s_from_end=back)
            if near(q) > 3.5:
                self.get_logger().info(f"경사로 앞 목표를 {back:.0f} m 전으로 물림: 다른 층 경로 lanelet 과 겹침 ({pose[0]:.1f},{pose[1]:.1f}) → ({q[0]:.1f},{q[1]:.1f})"); return q
        self.get_logger().warn("경사로 앞 목표: 다른 층 경로와 안 겹치는 곳을 못 찾음"); return pose
    def fix_psim_z(self):
        """psim 전용: simple_planning_simulator 는 z 를 궤적에서 가져와, 경사로 끝에서 시작한 freespace 주차 후
        차가 바닥보다 ~1 m 위에 떠 있게 된다 → scenario_selector 가 차로 위로 보지 않아 Parking 에서 못 벗어남.
        주차면에서 출발할 때 z 가 바닥과 0.5 m 넘게 다르면 /initialpose 를 바닥 높이로 다시 준다."""
        e, q = getattr(self, "ego_xyz", None), getattr(self, "ego_q", None)
        if not self.get_parameter("psim_fix_z").value or e is None or q is None: return
        c = [(math.hypot(e[0] - x, e[1] - y), z) for x, y, z in self.out_starts]
        d, zf = min(c) if c else (1e9, 0)
        if d > 3.0 or abs(e[2] - zf) < 0.5: return
        from geometry_msgs.msg import PoseWithCovarianceStamped
        m = PoseWithCovarianceStamped(); m.header.frame_id = "map"; m.header.stamp = self.get_clock().now().to_msg()
        m.pose.pose.position.x, m.pose.pose.position.y, m.pose.pose.position.z = e[0], e[1], zf; m.pose.pose.orientation = q
        cov = [0.0] * 36; cov[0] = cov[7] = 0.25; cov[35] = 0.068; m.pose.covariance = cov
        self.pub_init.publish(m); self.get_logger().info(f"psim z 보정 {e[2]:.2f} → {zf:.2f} (주차면 바닥)"); time.sleep(3.0)
    def start_legs(self, goal, goal_floor):
        self.fix_psim_z()
        self.final_goal = goal; self.goal_floor = goal_floor
        self.legs = self.legs_for(self.ego, goal_floor, goal); self.leg_i = 0
        # 구간이 끝난 뒤 ego 가 있을 층: 경사로 앞 = 출발 층, 경사로 통과 = 다음 층, 마지막 = 목표 층
        path = self.floor_path(self.ego, goal_floor); self.leg_floor = []
        for x, y in zip(path[:-1], path[1:]): self.leg_floor += [x, y]
        self.leg_floor.append(goal_floor)
        self.get_logger().info(f"경로 {' → '.join(path)}: 구간 {len(self.legs)} — " + " | ".join(f"{'+'.join(l)}: {w}" for l, _, w in self.legs))
        return self.run_leg()
    def srv_route(self, req, res):
        req_floor = None
        if "#" in req.header.frame_id:                         # psim_parking.py --floor: "map#B2" → 겹친 층에서 목표 층 지정
            req.header.frame_id, req_floor = req.header.frame_id.split("#", 1)
        p = req.goal.position; g = req_floor or self.floor_at(p.x, p.y, p.z, self.ego)
        r = self.start_legs(req.goal, g)
        if r is None: res.status.success = False; res.status.message = "set_route_points 응답 없음"
        else: res.status = r.status
        return res
    def rviz_goal(self, m):
        if self.legs: return
        p = m.pose.position; g = self.floor_at(p.x, p.y, p.z, self.ego)
        if g != self.ego or self.want(g) != self.active:
            threading.Thread(target=self.start_legs, args=(m.pose, g), daemon=True).start()

    # ---------- 교체 ----------
    def layer_ids(self, names):
        """레이어들에 원래 들어 있는 lanelet id (문자열)"""
        if not hasattr(self, "_roots"): self._roots = {n: ET.parse(self.D + f).getroot() for n, f in self.info["files"].items()}
        if not hasattr(self, "_lids"): self._lids = {n: {r.get("id") for r in root.findall("relation")} for n, root in self._roots.items()}
        return set().union(*[self._lids[n] for n in names])
    def compose(self, names, keep_near=None):
        """주차면 출차 lanelet(*_out_*)은 keep_near=(x,y) 3 m 안(지금 차가 서 있는 칸)만 남기고 모두 뺀다.
        Autoware 는 목표에서 가장 가까운 lanelet 을 목표 lanelet 으로 잡는데, 그게 다른 칸의 출차 lanelet
        (들어오는 길 없음)이면 경로가 비어 버림 (2026-11-27)"""
        keep = tuple(keep_near or ())                              # ((x,y), ...): 지금 칸 + 이전에 출발한 칸들
        # behavior_path_planner 는 이전 경로를 계속 들고 있어, 그 lanelet 이 새 지도에 없으면 죽는다
        # (NoSuchPrimitiveError) → 지금 경로의 lanelet 은 다른 레이어 것이라도 함께 싣는다 (2026-11-27)
        extra = sorted(set(str(i) for i in getattr(self, "route_ids", [])) - self.layer_ids(names))
        self.loaded_extra = set(extra)
        import hashlib
        sfx = ("_noout" if not keep else "_k" + "_".join("%.0f_%.0f" % k for k in keep)) + \
              ("_r" + hashlib.md5(",".join(extra).encode()).hexdigest()[:8] if extra else "")
        path = f"{OUT}/{'+'.join(names)}{sfx}.osm"
        if os.path.exists(path): return path
        if not hasattr(self, "_roots"): self._roots = {n: ET.parse(self.D + f).getroot() for n, f in self.info["files"].items()}
        N, W, R = {}, {}, {}
        for n in names:
            for e in self._roots[n]:
                {"node": N, "way": W, "relation": R}.get(e.tag, {}).setdefault(e.get("id"), e)
        n_extra = 0
        if extra:
            allN, allW, allR = {}, {}, {}
            for root in self._roots.values():
                for e in root: {"node": allN, "way": allW, "relation": allR}.get(e.tag, {}).setdefault(e.get("id"), e)
            def add_rel(rid, depth=0):
                nonlocal n_extra
                if rid in R or rid not in allR or depth > 2: return
                r = allR[rid]; R[rid] = r; n_extra += 1
                for m in r.findall("member"):
                    ref = m.get("ref")
                    if m.get("type") == "way" and ref in allW and ref not in W:
                        W[ref] = allW[ref]
                        for nd in allW[ref].findall("nd"): N.setdefault(nd.get("ref"), allN[nd.get("ref")])
                    elif m.get("type") == "node" and ref in allN: N.setdefault(ref, allN[ref])
                    elif m.get("type") == "relation": add_rel(ref, depth + 1)
            for rid in extra: add_rel(rid)
            self.get_logger().info(f"현재 경로 lanelet {len(extra)} 개 중 다른 레이어 것 {n_extra} 개 함께 실음")
        if True:
            tg = lambda e, k: next((t.get("v") for t in e.findall("tag") if t.get("k") == k), None)
            for rid, r in list(R.items()):
                if "_out_" not in (tg(r, "name") or "") or rid in extra: continue
                lw = next(m.get("ref") for m in r.findall("member") if m.get("role") == "left")
                n0 = N[W[lw].find("nd").get("ref")]
                x0, y0 = float(tg(n0, "local_x")), float(tg(n0, "local_y"))
                if all(math.hypot(x0 - k[0], y0 - k[1]) > 3.0 for k in keep): del R[rid]
        out = ET.Element("osm", version="0.6", generator="sv map_layer_manager"); ET.SubElement(out, "MetaInfo", format_version="1", map_version="1")
        for d in (N, W, R):
            for e in d.values(): out.append(e)
        ET.ElementTree(out).write(path, encoding="utf-8", xml_declaration=True); return path
    def switch(self, names, why, keep_near=None, force=False):
        with self.lock:
            key = (names, keep_near)
            if key == getattr(self, "active_key", None) and not force: return
            self.active_key = key
            path = self.compose(names, keep_near); old = self.proc
            sim = self.get_parameter("use_sim_time").value
            self.proc = subprocess.Popen(["/opt/autoware/lib/autoware_map_loader/autoware_lanelet2_map_loader", "--ros-args",   # ros2 run 래퍼를 쓰면 terminate 가 래퍼만 죽여 로더가 남음
                                          "-r", f"__node:=sv_layer_loader_{int(time.time())}", "-r", "__ns:=/map", "-r", "output/lanelet2_map:=/map/vector_map",
                                          "-p", f"lanelet2_map_path:={path}", "-p", "center_line_resolution:=5.0", "-p", "use_waypoints:=true",
                                          "-p", "allow_unsupported_version:=true", "-p", f"use_sim_time:={str(sim).lower()}"],
                                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if old is not None:
                def _stop(p=old):                               # 새 지도가 퍼진 뒤 이전 로더 종료 (안 죽으면 kill)
                    p.terminate()
                    try: p.wait(timeout=5)
                    except subprocess.TimeoutExpired: p.kill()
                threading.Timer(5.0, _stop).start()
            self.get_logger().info(f"지도 레이어 {'+'.join(self.active)} → {'+'.join(names)} ({why})")
            self.active = names; self.pub_layer.publish(String(data="+".join(names)))


def main():
    rclpy.init(); n = LayerManager(); ex = MultiThreadedExecutor(num_threads=4); ex.add_node(n)
    try: ex.spin()
    except KeyboardInterrupt: pass
    finally:
        if n.proc: n.proc.terminate()


if __name__ == "__main__":
    main()
