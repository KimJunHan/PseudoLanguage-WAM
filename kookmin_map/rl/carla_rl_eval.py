"""잔차 RL 정책의 CARLA 국민대 3D 월드 폐루프 평가 (sim2sim: 경량 2D 환경 → 실제 차량 동역학·경사·곡선 도로).

구성
  - ego: CARLA 물리 차량(vehicle.lincoln.mkz_2020, 소나타 DN8 대역). 정책·기본 제어기 출력 (조향각 rad, 가속 m/s²) 을
    조향 = rad / 앞바퀴 최대 조향각, 가속 → 속도 추종 + 경사 보상 throttle/brake 로 넣는다.
  - 좌표: 캠퍼스 도로 경로(차로 중심선, 2 m 간격)를 따라 Frenet (s, d). 정책 관측은 학습과 같은 '직선 도로' 형식 (s = x, d = y, 경로 접선 대비 방위 = h).
  - 시나리오 물체: ScenarioEnv 의 물체 거동(돌발 발동, 대향차 양보·비켜 주기)을 그대로 쓰고 CARLA 액터(물리 끔)로 비춘다.
  - 인지: 학습 환경과 같은 참값 + 가림 규칙 (HiP-AD 검출은 아직 넣지 않음).
  - 매 틱: CARLA ego 상태 → env ego 상태 덮어쓰기 → env.step(정책 행동) 으로 제어량(env.last_u)·물체·지표 계산 → CARLA 에 제어 → tick.
판정·지표는 env 와 같다 (성공, 충돌(OBB), min TTC). CARLA 충돌 센서 횟수도 따로 기록.
  (sv 컨테이너, CARLA 2100 에 Kookmin_carla_3d 가 올라간 상태: python3 scripts/load_kookmin_world.py)
  python3 rl/carla_rl_eval.py --policies base,ppo_s0,ppo+occl+rlag_s0 --eps 3 --out logs/carla_rl
"""
import argparse, csv, json, math, os, sys, time
import numpy as np
import carla
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scenario_env import WB, ScenarioEnv, KINDS_V3, LW, DT

ap = argparse.ArgumentParser()
ap.add_argument("--host", default="localhost"); ap.add_argument("--port", type=int, default=2100)
ap.add_argument("--policies", default="base,ppo_s0,ppo+occl+rlag_s0"); ap.add_argument("--runs", default="runs_v6")
ap.add_argument("--kinds", default=",".join(KINDS_V3)); ap.add_argument("--eps", type=int, default=3); ap.add_argument("--sites", type=int, default=4)
ap.add_argument("--out", default="/workspace/sv/logs/carla_rl"); ap.add_argument("--seed0", type=int, default=20000); ap.add_argument("--trace", action="store_true")
ap.add_argument("--video", default="", help="에피소드별 추적 카메라 프레임(jpg)+meta 저장 폴더 (발표 영상용)")
ap.add_argument("--shield", type=float, default=0.0, help=">0: 오른쪽 경계 보호 — Frenet d 가 −shield m 보다 오른쪽이면 왼쪽 조향 하한 (캠퍼스 도로는 차로 끝 = 연석)")
ap.add_argument("--shield_hi", type=float, default=3.4, help="왼쪽 경계 보호: d 상한 (m)")
ap.add_argument("--perc", action="store_true", help="HiP-AD 형 인지 오차를 모든 정책에 적용")
ap.add_argument("--dense", action="store_true", help="판정 대상 물체 추가 시나리오 (rl/scenario_env.py dense)")
ap.add_argument("--site_only", type=int, default=-1); ap.add_argument("--seeds", default="", help="쉼표 구분 시드 (지정 시 eps 대신)")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
ROUTE_LEN = 150.0

client = carla.Client(a.host, a.port); client.set_timeout(60.0)
world = client.get_world(); cmap = world.get_map(); bl = world.get_blueprint_library()
orig = world.get_settings(); s_ = world.get_settings(); s_.synchronous_mode = True; s_.fixed_delta_seconds = DT
s_.substepping = True; s_.max_substep_delta_time = 0.01; s_.max_substeps = 10; world.apply_settings(s_)


# ------------------------------------------------------------------ 경로 (Frenet)
def find_sites(n):
    """왼쪽 LW m 에 반대 방향 차로가 붙은 도로 · 차로폭 2.8–4.5 m · 10 m 당 방위 변화 < 20° · 지상 인 150 m 경로를 n 곳 (서로 80 m 이상)"""
    out = []
    for wp in cmap.generate_waypoints(10.0):
        if wp.lane_type != carla.LaneType.Driving or wp.transform.location.z < -2.0: continue
        chain = [wp]; ok = True
        while len(chain) * 2.0 < ROUTE_LEN:
            nx = chain[-1].next(2.0)
            if not nx: ok = False; break
            w = nx[0]
            if not (2.8 < w.lane_width < 4.6) or w.transform.location.z < -2.0: ok = False; break
            chain.append(w)
        if not ok: continue
        yaw = np.unwrap(np.radians([c.transform.rotation.yaw for c in chain]))
        if np.abs(yaw[5:] - yaw[:-5]).max() > math.radians(25): continue
        # 이 지도는 차로마다 도로가 따로라 get_left_lane 이 없음 → 왼쪽 LW m 에 반대 방향 차로가 있는지 직접 확인 (90 % 이상)
        opp = 0
        for c in chain[::3]:
            t = c.transform; f = t.get_forward_vector(); q = carla.Location(t.location.x + f.y * LW, t.location.y - f.x * LW, t.location.z)
            o = cmap.get_waypoint(q, project_to_road=True, lane_type=carla.LaneType.Driving)
            dy = abs((o.transform.rotation.yaw - t.rotation.yaw + 180) % 360 - 180)
            opp += int(o is not None and dy > 150 and o.transform.location.distance(q) < 1.0)
        if opp < 0.9 * len(chain[::3]): continue
        if any(wp.transform.location.distance(o[0].transform.location) < 80 for o in out): continue
        out.append(chain)
        if len(out) >= n: break
    return out


class Route:
    def __init__(self, chain):
        self.P = np.array([[c.transform.location.x, c.transform.location.y, c.transform.location.z] for c in chain])
        self.s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(self.P[:, :2], axis=0), axis=1))]
        self.yaw = np.unwrap(np.radians([c.transform.rotation.yaw for c in chain]))
        k = -np.gradient(self.yaw, self.s); n = 5; self.kap = np.convolve(np.pad(k, n, mode="edge"), np.ones(2 * n + 1) / (2 * n + 1), "valid")   # env 규약(왼쪽 +) 곡률, 약 20 m 평활
        self.width = float(np.mean([c.lane_width for c in chain])); self.grade = float((self.P[-1, 2] - self.P[0, 2]) / self.s[-1])

    def at(self, s):
        s = float(np.clip(s, 0, self.s[-1])); x = np.interp(s, self.s, self.P[:, 0]); y = np.interp(s, self.s, self.P[:, 1])
        z = np.interp(s, self.s, self.P[:, 2]); yw = np.interp(s, self.s, self.yaw); return x, y, z, yw

    def kappa(self, s): return float(np.interp(s, self.s, self.kap))

    def to_world(self, s, d, h, dz=0.0):
        """env (s, d 왼쪽 +, h 왼쪽 +) → CARLA Transform (y 오른쪽, yaw 오른쪽 +). 경로 끝 너머는 접선으로 늘림"""
        s0 = float(np.clip(s, 0, self.s[-1])); x, y, z, yw = self.at(s0); ex = s - s0
        tx, ty = math.cos(yw), math.sin(yw); lx, ly = ty, -tx                 # CARLA 왼쪽 법선
        return carla.Transform(carla.Location(x + tx * ex + lx * d, y + ty * ex + ly * d, z + dz), carla.Rotation(yaw=math.degrees(yw - h)))

    def to_frenet(self, loc, yaw_deg, hint=0.0):
        i0 = max(0, np.searchsorted(self.s, hint - 10) - 1); i1 = min(len(self.s) - 1, np.searchsorted(self.s, hint + 20) + 1)
        best = None
        for i in range(i0, i1):
            p, q = self.P[i, :2], self.P[i + 1, :2]; v = q - p; L2 = float(v @ v) or 1e-9
            u = float(np.clip((np.array([loc.x, loc.y]) - p) @ v / L2, 0, 1)); c = p + u * v; dd = math.hypot(loc.x - c[0], loc.y - c[1])
            if best is None or dd < best[0]: best = (dd, i, u)
        _, i, u = best; s = self.s[i] + u * (self.s[i + 1] - self.s[i]); x, y, z, yw = self.at(s)
        tx, ty = math.cos(yw), math.sin(yw); d = (loc.x - x) * ty + (loc.y - y) * (-tx)
        if i == len(self.s) - 2 and u >= 1.0: s += (loc.x - x) * tx + (loc.y - y) * ty   # 경로 끝 너머
        h = -(math.radians(yaw_deg) - yw); h = (h + math.pi) % (2 * math.pi) - math.pi
        return s, d, h


# ------------------------------------------------------------------ 액터 풀 (한 번만 만들고 재사용, 안 쓸 땐 하늘에 둠)
# 종류별 CARLA 모델 목록 (풀에서 차례로 돌려 써 다양화). env Obj.bp 로 고름: parked/oncoming/car = 승용, van/truck/bus = 큰 차 (2026-12-02 dense)
BP = {"ped": ["walker.pedestrian.00%02d" % i for i in (1, 5, 9, 12, 15, 18, 21, 26)], "worker": ["walker.pedestrian.0030", "walker.pedestrian.0031", "walker.pedestrian.0032"],
      "bike": ["vehicle.bh.crossbike", "vehicle.gazelle.omafiets"], "scooter": ["vehicle.vespa.zx125", "vehicle.diamondback.century"],
      "moto": ["vehicle.yamaha.yzf", "vehicle.kawasaki.ninja", "vehicle.harley-davidson.low_rider"],
      "car": ["vehicle.tesla.model3", "vehicle.audi.a2", "vehicle.toyota.prius", "vehicle.nissan.patrol_2021", "vehicle.mini.cooper_s_2021", "vehicle.citroen.c3",
              "vehicle.audi.etron", "vehicle.seat.leon", "vehicle.lincoln.mkz_2017", "vehicle.chevrolet.impala"],
      "van": ["vehicle.mercedes.sprinter", "vehicle.volkswagen.t2_2021", "vehicle.ford.ambulance"], "truck": ["vehicle.carlamotors.european_hgv", "vehicle.carlamotors.carlacola"],
      "bus": ["vehicle.mitsubishi.fusorosa"], "cone": ["static.prop.constructioncone", "static.prop.trafficcone01"], "drum": ["static.prop.barrel"], "barrier": ["static.prop.streetbarrier"]}
POOL_N = {"ped": 8, "worker": 3, "bike": 2, "scooter": 2, "moto": 3, "car": 10, "van": 3, "truck": 2, "bus": 2, "cone": 14, "drum": 2, "barrier": 2}
DZ = {"ped": 0.95, "worker": 0.95}
pool = {}; park = []; ego = colsens = cam = None; VQ = []; VLOSS = []


def pool_key(o):
    k = getattr(o, "bp", o.kind)
    if k in ("parked", "oncoming"): k = "car"
    if k not in pool: k = "cone" if o.cls == "cone" else ("ped" if o.cls == "vru" else "car")
    return k


def place_objects(env, route, used):
    cnt = {}; rot = getattr(env, "_pool_rot", 0)              # 에피소드마다 풀 시작 위치를 바꿔 모델 다양화
    for o in env.objs:
        k = pool_key(o)
        i = cnt.get(k, 0); cnt[k] = i + 1
        if i >= len(pool[k]): continue
        act = pool[k][(i + rot) % len(pool[k])]; used.add(act.id)
        act.set_transform(route.to_world(o.x, o.y, o.h, DZ.get(k, 0.05)))
    for act, tf in park:
        if act.id not in used: act.set_transform(tf)


class Long:
    """가속 명령 → throttle/brake: 명령 속도 적분 + 속도 오차 되먹임 + 경사(피치) 보상"""
    def __init__(self, v): self.vc = v
    def __call__(self, acc, v, pitch_deg):
        self.vc = max(0.0, self.vc + acc * DT)
        if abs(self.vc - v) > 2.0: self.vc = v + math.copysign(2.0, self.vc - v)
        a_req = acc + 1.0 * (self.vc - v) + 9.81 * math.sin(math.radians(pitch_deg))
        if self.vc < 0.05 and v < 0.3: return 0.0, 1.0
        if a_req >= -0.2: return float(np.clip(a_req / 3.5 + 0.05, 0, 1)), 0.0
        return 0.0, float(np.clip(-a_req / 7.5, 0, 1))


def load_policy(name):
    """name: base | <runs 아래 폴더 이름> (예: ppo+occl+rlag_s0). 폴더 이름의 모듈로 env 옵션을 맞춘다"""
    if name == "base": return None, {}
    from stable_baselines3 import PPO
    if name.startswith("hybrid"):                    # hybrid<콘 인지 m>:<RL 폴더> = 공사 구역은 규칙 계획기(rl/expert.py), 그 밖은 RL
        from expert import Hybrid
        pre, base_name = name.split(":", 1); m, kw = load_policy(base_name); cap = pre.endswith("c")     # hybrid30c = + 가림 속도 제한·서행 진입
        kw = dict(kw, det_cone=float(pre[6:].rstrip("c") or 10))
        return Hybrid(m, {} if cap else None), kw
    mods = set(name.rsplit("_s", 1)[0].split("+")[1:]); kw = dict(occl="occl" in mods, post="post" in mods, road="road" in mods, perc="perc" in mods or a.perc)
    if "rlag" in mods: kw.update(cost_v="rss", cost_scale={"construction": 0.1, "construction_closure": 0.1})
    return PPO.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), a.runs, name, "model"), device="cpu"), kw


def run_episode(model, kw, route, kind, seed):
    env = ScenarioEnv(kinds=[kind], reward_v=6, **dict(kw, **({"dense": True} if a.dense else {}))); obs, _ = env.reset(seed=seed, options={"kind": kind}); env._pool_rot = seed
    if model is not None and hasattr(model, "reset"): model.reset()
    tf = route.to_world(0.0, 0.0, 0.0, 0.3); ego.set_transform(tf); ego.set_target_velocity(carla.Vector3D(0, 0, 0)); ego.apply_control(carla.VehicleControl(brake=1.0))
    used = set(); place_objects(env, route, used)
    for _ in range(5): world.tick()
    fwd = tf.get_forward_vector(); v0 = env.v_cruise
    for _ in range(3):                  # 학습 환경처럼 순항 속도로 시작 (앞서 건 brake=1 을 풀지 않으면 v 가 0.7 v0 로 떨어진 채 시작함)
        ego.apply_control(carla.VehicleControl(throttle=0.0, brake=0.0)); ego.set_target_velocity(carla.Vector3D(fwd.x * v0, fwd.y * v0, fwd.z * v0)); world.tick()
    VQ.clear(); vdir = None; vmeta = []
    if a.video:
        vdir = os.path.join(a.video, f"{PNAME}_{kind}_{seed}"); os.makedirs(vdir, exist_ok=True)
    lon = Long(v0); col0 = col_n[0]; done = False; err = []; s_hint = 0.0; term = trunc = False; steps = 0
    while not done:
        T = ego.get_transform(); vel = ego.get_velocity(); v = math.hypot(vel.x, vel.y)
        s, d, h = route.to_frenet(T.location, T.rotation.yaw, s_hint); s_hint = s
        pred = (env.x, env.y)
        if steps: err.append(math.hypot(s - pred[0], d - pred[1]))                # 2D 운동학 1 스텝 예측 vs 실제 CARLA
        env.x, env.y, env.h, env.v = s, d, h, v
        obs = env._obs()
        if model is None: act = np.zeros(3, np.float32)
        elif hasattr(model, "ex"): act = model(env, obs)                       # Hybrid
        else: act = model.predict(obs, deterministic=True)[0]
        obs, r, term, trunc, info = env.step(act); done = term or trunc; steps += 1
        st, acc = env.last_u; th, br = 0.0, 0.0
        if a.shield > 0 and d < -a.shield + 0.25:          # 경계 보호: 경계까지 거리·방위로 왼쪽 조향 하한 (PD), 정책 조향이 더 왼쪽이면 그대로
            st = max(st, float(np.clip(0.25 * (-a.shield + 0.25 - d) - 0.9 * h, -0.05, 0.35)))
        if a.shield > 0 and d > a.shield_hi - 0.25:        # 왼쪽(대향 차로 바깥) 경계도 같은 방식 — 회피 때 목표 3.5 m 를 지나쳐 왼쪽 연석에 걸림
            st = min(st, -float(np.clip(0.25 * (d - a.shield_hi + 0.25) + 0.9 * h, -0.05, 0.35)))
        # 종방향: 진행 방향 속도 직접 지정. CARLA 링컨은 brake 0.1 에서 이미 9–13 m/s² 로 포화하고 저단 엔진 브레이크가 −5 m/s² 라
        # (rl/carla_long_sysid.py) throttle/brake 대응표로는 정책의 작은 감속 명령이 급정지가 됨 → 판단 검증엔 속도 추종 이상화
        if steps > 1: VLOSS.append(vt_last - v)                                    # 지정 속도 대비 다음 틱 실측 손실 (엔진 브레이크·저항)
        vt = max(0.0, v + acc * DT); vt_last = vt; fw = T.get_forward_vector(); ego.set_target_velocity(carla.Vector3D(fw.x * vt, fw.y * vt, fw.z * vt))
        if a.trace and steps % 5 == 1:
            print(f"t {env.t:5.1f} s {s:6.1f} d {d:+.2f} h {h:+.3f} v {v:5.2f} vc {lon.vc:5.2f} act {np.round(act, 2)} base {np.round(env.base_u, 2)} u ({st:+.2f}, {acc:+.2f}) th {th:.2f} br {br:.2f} yref {env.y_ref:.2f} go {env.go}", flush=True)
        ego.apply_control(carla.VehicleControl(throttle=0.0, brake=0.0, steer=float(np.clip(-math.atan(math.tan(st) + WB * route.kappa(s)) / (MAXST * float(np.clip(0.93 - 0.01 * v, 0.7, 1.0))), -1, 1))))
        # 조향 이득 역보정: rl/carla_steer_sysid.py 측정 δ_eff/δ_cmd ≈ 0.93 − 0.01 v (소각 기준, 4–12 m/s)
        # env 조향 + = 왼쪽, CARLA + = 오른쪽. env 도로는 직선이므로 Frenet 조향 δ_F 에 경로 곡률 피드포워드: tan δ = tan δ_F + L·κ(s)
        used = set(); place_objects(env, route, used); fr = world.tick()
        if vdir:
            img = None; t_w = time.time()
            while img is None and time.time() - t_w < 3.0:      # 렌더 프레임이 tick 뒤에 늦게 도착 → 같은 frame 이 올 때까지 대기
                if not VQ: time.sleep(0.005); continue
                im = VQ.pop(0)
                if im.frame == fr: img = im
            if img is not None:
                arr = np.frombuffer(img.raw_data, np.uint8).reshape(img.height, img.width, 4)[:, :, :3]
                cv2.imwrite(os.path.join(vdir, f"{steps:05d}.jpg"), arr, [cv2.IMWRITE_JPEG_QUALITY, 92])
                vmeta.append(dict(i=steps, t=round(env.t, 2), s=round(s, 2), d=round(d, 2), v=round(v, 2), col=int(col_n[0] > col0), envcol=int(env.collided)))
    succ = bool(env._success() and env.x > env.goal_x) if term else False
    if a.trace and VLOSS: print(f"  v loss per tick: mean {np.mean(VLOSS):+.3f} m/s, at v<2: {np.mean([x for x in VLOSS]) :+.3f}", flush=True); VLOSS.clear()
    if a.trace: print("  ep", kind, seed, "succ", succ, "t", round(env.t, 1), "s", round(env.x, 1), "d", round(env.y, 2), "carla col with", sorted(set(col_who[-50:])) if col_n[0] > col0 else "-", flush=True); col_who.clear()
    if vdir:
        json.dump(dict(policy=PNAME, kind=kind, seed=seed, success=int(succ), collided=int(env.collided), carla_col=int(col_n[0] > col0), t=round(env.t, 1), frames=vmeta), open(os.path.join(vdir, "meta.json"), "w"))
    return dict(kind=kind, seed=seed, success=int(succ), collided=int(env.collided), carla_col=int(col_n[0] > col0), time=round(env.t, 1),
                min_ttc=round(min(env.min_ttc, 99), 2), avoidable=int(env.avoidable), pred_err_mean=round(float(np.mean(err)) if err else 0, 3),
                pred_err_max=round(float(np.max(err)) if err else 0, 3), cost=round(env.cost, 2))


try:
    sp0 = cmap.get_spawn_points()[0].location
    for k, n in POOL_N.items():
        for i in range(n):
            name = BP[k][i % len(BP[k])]
            if not bl.filter(name): name = "walker.pedestrian.0002" if k in ("ped", "worker") else "vehicle.audi.a2"
            tf = carla.Transform(carla.Location(sp0.x + 14.0 * (len(park) % 25), sp0.y + 14.0 * (len(park) // 25), sp0.z + 300.0))
            act = world.try_spawn_actor(bl.find(name), tf)
            if act is None: raise SystemExit(f"spawn 실패 {name}")
            act.set_simulate_physics(False); pool.setdefault(k, []).append(act); park.append((act, tf))
    ego = world.spawn_actor(bl.find("vehicle.lincoln.mkz_2020"), carla.Transform(carla.Location(sp0.x, sp0.y - 30, sp0.z + 320.0)))   # 하늘에서 만들고 에피소드마다 경로로 옮김
    col_n = [0]; colsens = world.spawn_actor(bl.find("sensor.other.collision"), carla.Transform(), attach_to=ego)
    col_who = []
    def _on_col(e):
        col_n[0] += 1; L_ = e.transform.location   # static.unknown(맵 메시) 위치 추적용으로 충돌 지점 좌표도 남김
        col_who.append((e.other_actor.type_id if e.other_actor is not None else "?") + (f"@({L_.x:.1f},{L_.y:.1f},{L_.z:.1f})" if a.trace else ""))
    colsens.listen(_on_col)
    pass
    if a.video:
        import cv2, json
        cb = bl.find("sensor.camera.rgb"); cb.set_attribute("image_size_x", "1280"); cb.set_attribute("image_size_y", "720"); cb.set_attribute("fov", "80")
        cam = world.spawn_actor(cb, carla.Transform(carla.Location(x=-8.5, z=4.2), carla.Rotation(pitch=-17)), attach_to=ego)   # 추적 카메라 (뒤 8.5 m, 위 4.2 m)
        cam.listen(VQ.append)
    world.tick()
    MAXST = math.radians(max(w.max_steer_angle for w in ego.get_physics_control().wheels))
    print(f"pool {sum(len(v) for v in pool.values())} actors, ego max steer {math.degrees(MAXST):.0f}°", flush=True)
    sites = [Route(c) for c in find_sites(a.sites)]
    print("sites:", [(round(r.P[0, 0]), round(r.P[0, 1]), f"폭 {r.width:.1f} m", f"경사 {r.grade * 100:+.1f} %", f"방위 변화 {math.degrees(r.yaw[-1] - r.yaw[0]):+.0f}°") for r in sites], flush=True)
    for pname in a.policies.split(","):
        PNAME = pname; model, kw = load_policy(pname); f = open(os.path.join(a.out, f"{pname.replace(chr(58), '__')}.csv"), "w", newline=""); w = None; t0 = time.time()
        for si, route in enumerate(sites):
            if a.site_only >= 0 and si != a.site_only: continue
            for kind in a.kinds.split(","):
                for sd in ([int(x) for x in a.seeds.split(",")] if a.seeds else [a.seed0 + 100 * si + ep for ep in range(a.eps)]):
                    row = dict(policy=pname, site=si, grade=round(route.grade * 100, 1), **run_episode(model, kw, route, kind, sd))
                    if w is None: w = csv.DictWriter(f, fieldnames=list(row)); w.writeheader()
                    w.writerow(row); f.flush()
            if a.trace: break
            print(f"  {pname} site {si} done {time.time() - t0:.0f}s", flush=True)
        f.close()
finally:
    world.apply_settings(orig)          # 비동기로 돌린 뒤 정리 (동기 모드에서 destroy 하지 않음)
    time.sleep(0.5)
    if colsens is not None: colsens.stop()
    if cam is not None: cam.stop()
    for x in [cam, colsens, ego] + [p for v in pool.values() for p in v]:
        try: x is not None and x.destroy()
        except Exception: pass
