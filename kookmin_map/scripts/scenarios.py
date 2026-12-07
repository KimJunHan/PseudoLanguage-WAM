"""ego 진행 차로 앞에 돌발 시나리오를 차례로 만든다 (drive 모드에서 run_autoware.sh 가 SCENARIOS=true 일 때 실행).

시나리오 (ego 앞 차로, 교차로가 아닌 직선 구간에 배치):
  parked     : 차로 오른쪽을 반쯤 막은 주차 차량 (핸드브레이크)                 → 왼쪽 회피(nudge)
  construction: 차로 오른쪽~중앙을 막는 공사 구간 (콘 테이퍼 + 경고판)           → 회피
  ped_dart   : 오른쪽 인도에서 갑자기 차도로 뛰어드는 보행자 (ego 25 m 앞)      → 정지(AEB)
  moto_cross : 오른쪽 길가에서 차로를 가로지르는 오토바이                         → 정지
  bike_slow  : 차로 오른쪽을 3 m/s 로 가는 자전거                                → 감속/회피
  --- 1. 마이크로 모빌리티 돌발 (가려진 곳에서, ego 도달 시간 TTC 로 발동해 속도와 무관하게 "갑자기") ---
  ped_occluded : 오른쪽 주차 차량 앞에 가려 있던 보행자가 차로로 뛰어듦 (TTC 2.2 s)  → 정지
  bike_occluded: 주차 차량 뒤에서 자전거가 차로를 가로지름 4.5 m/s (TTC 2.5 s)      → 정지
  scooter_cutin: 오른쪽 갓길의 스쿠터(vespa)가 비스듬히 차로로 끼어듦 6 m/s (TTC 2.5 s) → 감속
  --- 2. 공사 구간 ---
  construction_closure: 차로 전체 폐쇄(콘 테이퍼 + 바리케이드 + 작업자) → 반대 차로를 빌려 회피
결과: 시나리오마다 logs/scenario_results.csv (최소 이격·충돌·최소 TTC·정지 여부·통과 시간)
ego 가 시나리오 지점을 40 m 지나거나 생성 후 120 s(벽시계)가 지나면 제거하고, 일정 간격 뒤 다음 시나리오를 만든다.
주의: sync mode 에서 world.tick() 은 interface 만 호출한다(여기서 tick 하면 안 됨). actor 제거는 batch DestroyActor.

    python scripts/scenarios.py [--types parked,construction,ped_dart,moto_cross,bike_slow] [--gap 15]
"""
import argparse
import math
import os
import random
import signal
import time

import carla

ALL = ["parked", "construction", "ped_dart", "moto_cross", "bike_slow",
       "ped_occluded", "bike_occluded", "scooter_cutin", "construction_closure"]
TTC_TRIG = {"ped_occluded": 2.2, "bike_occluded": 2.5, "scooter_cutin": 2.5}   # ego 가 그 지점까지 이 시간(s) 안에 닿으면 발동
BIKES = ("bh.", "gazelle", "diamondback")


def ahead_wp(m, ego, dist):
    """ego 차로를 따라 dist m 앞의 waypoint (교차로 안이면 None)."""
    wp = m.get_waypoint(ego.get_location(), project_to_road=True, lane_type=carla.LaneType.Driving)
    yaw = ego.get_transform().rotation.yaw
    if abs((wp.transform.rotation.yaw - yaw + 180) % 360 - 180) > 90:   # 반대 차로로 잡힌 경우
        return None
    acc = 0.0
    while acc < dist:
        nxt = wp.next(2.0)
        if not nxt:
            return None
        wp = nxt[0]
        acc += 2.0
        if wp.is_junction:
            return None
    for d in (6.0, 12.0):                                  # 앞뒤로 직선·비교차로 확인
        n = wp.next(d)
        if not n or n[0].is_junction:
            return None
    return wp


def offset(tf, right=0.0, fwd=0.0, z=0.0):
    r, f = tf.get_right_vector(), tf.get_forward_vector()
    l = tf.location
    return carla.Location(l.x + r.x * right + f.x * fwd, l.y + r.y * right + f.y * fwd, l.z + z)


class Runner:
    def __init__(self, client, world, rng):
        self.client, self.world, self.rng = client, world, rng
        self.m = world.get_map()
        self.bl = world.get_blueprint_library()
        self.active = None               # dict(kind, ids, loc, t0, ...)

    def _spawn(self, bp_id, tf):
        bp = self.bl.find(bp_id) if "*" not in bp_id else self.rng.choice(self.bl.filter(bp_id))
        if bp.has_attribute("role_name"):
            bp.set_attribute("role_name", "scenario")
        if bp.has_attribute("is_invincible"):
            bp.set_attribute("is_invincible", "false")
        a = self.world.try_spawn_actor(bp, tf)
        return a

    def start(self, kind, ego):
        dist = {"ped_dart": 32.0, "moto_cross": 35.0}.get(kind, 45.0)
        wp = ahead_wp(self.m, ego, dist)
        if wp is None:
            return False
        tf, hw = wp.transform, wp.lane_width / 2
        acts, extra = [], {}
        if kind == "parked":
            t = carla.Transform(offset(tf, right=hw - 0.9, z=0.3), tf.rotation)
            a = self._spawn("vehicle.*", t)
            if a is not None:
                a.apply_control(carla.VehicleControl(hand_brake=True, brake=1.0))
                acts.append(a)
        elif kind == "construction":
            for i, (f, r) in enumerate([(-8, hw - 0.3), (-5, hw - 0.9), (-2, hw - 1.5), (0, hw - 1.8), (3, hw - 1.8),
                                        (6, hw - 1.8)]):
                a = self._spawn("static.prop.constructioncone", carla.Transform(offset(tf, right=r, fwd=f, z=0.1)))
                acts += [a] if a else []
            a = self._spawn("static.prop.trafficwarning", carla.Transform(offset(tf, right=hw - 0.9, fwd=1.5, z=0.1),
                                                                          tf.rotation))
            acts += [a] if a else []
        elif kind == "ped_dart":
            t = carla.Transform(offset(tf, right=hw + 0.3, z=1.0), carla.Rotation(yaw=tf.rotation.yaw - 90))   # 도로 가장자리 (인도 평면은 빠짐)
            a = self._spawn("walker.pedestrian.*", t)
            if a is not None:
                acts.append(a)
                r = tf.get_right_vector()
                extra["dir"] = carla.Vector3D(-r.x, -r.y, 0.0)   # 오른쪽 인도 → 차도(왼쪽)로
        elif kind == "moto_cross":
            t = carla.Transform(offset(tf, right=hw + 1.5, z=0.3), carla.Rotation(yaw=tf.rotation.yaw - 90))
            bp = self.rng.choice([b.id for b in self.bl.filter("vehicle.*")
                                  if b.get_attribute("number_of_wheels").as_int() == 2
                                  and not any(k in b.id for k in ("bh.", "gazelle", "diamondback"))] or ["vehicle.yamaha.yzf"])
            a = self._spawn(bp, t)
            if a is not None:
                acts.append(a)
        elif kind == "bike_slow":
            t = carla.Transform(offset(tf, right=hw - 0.6, z=0.3), tf.rotation)
            bp = self.rng.choice([b.id for b in self.bl.filter("vehicle.*")
                                  if any(k in b.id for k in ("bh.", "gazelle", "diamondback"))] or ["vehicle.bh.crossbike"])
            a = self._spawn(bp, t)
            if a is not None:
                acts.append(a)
        elif kind in ("ped_occluded", "bike_occluded"):
            # 가림막: 차로 오른쪽 가장자리에 주차 차량, 돌발 주체는 그 바로 앞(보행자)/뒤(자전거) 인도 쪽에 숨김
            car = self._spawn("vehicle.*", carla.Transform(offset(tf, right=hw + 0.2, fwd=-3.0, z=0.3), tf.rotation))
            if car is not None:
                car.apply_control(carla.VehicleControl(hand_brake=True, brake=1.0)); acts.append(car)
            if kind == "ped_occluded":
                # 인도는 3D 맵에서 지형 평면이라 보행자가 빠져 떨어짐(2026-11-27 min_gap 40 m) → 도로 가장자리, 주차 차량 앞범퍼 바로 앞
                a = self._spawn("walker.pedestrian.*", carla.Transform(offset(tf, right=hw - 0.3, fwd=0.3, z=1.0), carla.Rotation(yaw=tf.rotation.yaw - 90)))
            else:
                bp = self.rng.choice([b.id for b in self.bl.filter("vehicle.*") if any(k in b.id for k in BIKES)] or ["vehicle.bh.crossbike"])
                a = self._spawn(bp, carla.Transform(offset(tf, right=hw + 1.6, fwd=-6.5, z=0.3), carla.Rotation(yaw=tf.rotation.yaw - 75)))
                # 발동 기준 = 자전거 진행선이 ego 차로 중심을 지나는 점 (rl/scenario_env.py bike_trig="conflict" 와 같음).
                # 2026-12-01 이전엔 시나리오 지점(tf) 기준 → 실제 충돌 지점까지 TTC 가 설정보다 짧고, 느린 ego 일수록 자전거 옆에서 발동
                extra["trig_loc"] = offset(tf, fwd=-6.5 + (hw + 1.6) / math.tan(math.radians(75)))
            if a is None:
                self.client.apply_batch([carla.command.DestroyActor(x.id) for x in acts]); return False
            acts.insert(0, a)                                  # actors[0] = 돌발 주체
            r = tf.get_right_vector(); extra["dir"] = carla.Vector3D(-r.x, -r.y, 0.0)
        elif kind == "scooter_cutin":
            bp = "vehicle.vespa.zx125" if self.bl.filter("vehicle.vespa.*") else "vehicle.yamaha.yzf"
            a = self._spawn(bp, carla.Transform(offset(tf, right=hw + 1.2, fwd=-4.0, z=0.3), carla.Rotation(yaw=tf.rotation.yaw - 30)))
            if a is not None:
                acts.append(a)
        elif kind == "construction_closure":
            # 차로 전체 폐쇄: 30 m 테이퍼(오른쪽 → 중앙선) + 12 m 폐쇄 구간 + 끝 바리케이드, 작업자 1명, 경고판
            for i in range(9):                                 # 테이퍼 콘
                f = -30.0 + i * 3.75; rgt = hw - 0.3 - (2 * hw - 0.6) * i / 8
                c = self._spawn("static.prop.constructioncone", carla.Transform(offset(tf, right=rgt, fwd=f, z=0.1))); acts += [c] if c else []
            for f in (3.0, 6.0, 9.0, 12.0):                    # 중앙선 따라 콘
                c = self._spawn("static.prop.constructioncone", carla.Transform(offset(tf, right=-hw + 0.3, fwd=f, z=0.1))); acts += [c] if c else []
            for rgt in (-hw + 1.0, 0.0, hw - 1.0):             # 끝 바리케이드
                b = self._spawn("static.prop.streetbarrier", carla.Transform(offset(tf, right=rgt, fwd=14.0, z=0.1), carla.Rotation(yaw=tf.rotation.yaw + 90))); acts += [b] if b else []
            w_ = self._spawn("static.prop.trafficwarning", carla.Transform(offset(tf, right=hw - 0.8, fwd=-36.0, z=0.1), tf.rotation)); acts += [w_] if w_ else []
            wk = self._spawn("walker.pedestrian.*", carla.Transform(offset(tf, right=0.5, fwd=7.0, z=1.0), tf.rotation)); acts += [wk] if wk else []
        if not acts:
            return False
        self.active = dict(kind=kind, actors=acts, loc=tf.location, t0=time.time(), go=False, **extra)
        self.active.update(min_gap=1e9, min_ttc=1e9, collided=False, stopped=False, v_trig=None, t_trig=None, avoidable=True, v_impact=0.0)
        print(f"scenario {kind} at ({tf.location.x:.0f},{tf.location.y:.0f}), {len(acts)} actors", flush=True)
        return True

    def update(self, ego):
        s = self.active
        el = ego.get_location()
        d = el.distance(s["loc"])
        a0 = s["actors"][0]
        # 트리거: ego 가 가까워지면 움직이기 시작
        v_ego = ego.get_velocity(); spd = math.hypot(v_ego.x, v_ego.y)
        lp = s.get("last_ego")                     # ego 리스폰(차로 이탈·정체 시 drive 노드가 순간이동) → 이 시나리오는 무효
        s["last_ego"] = el
        if lp is not None and el.distance(lp) > 15.0:
            self.clear("ego_respawn"); return
        if not s["go"]:
            d = el.distance(s.get("trig_loc", s["loc"]))           # 발동·회피 가능 판정 거리 (bike_occluded 는 자전거 교차점)
            trig = {"ped_dart": 22.0, "moto_cross": 26.0, "bike_slow": 60.0}.get(s["kind"])
            ttc = TTC_TRIG.get(s["kind"])
            fire = (trig is not None and d < trig) or (ttc is not None and d < 45.0 and d / max(spd, 1.0) < ttc)
            if fire:
                s["go"], s["t_go"] = True, time.time(); s["v_trig"], s["d_trig"] = spd, d
                s["avoidable"] = d > spd * 0.3 + spd ** 2 / (2 * 8.0)      # 발동 순간 정지 가능 거리(지연 0.3 s, 8 m/s²) 안이면 회피 불가
                print(f"scenario {s['kind']} 발동: 거리 {d:.1f} m, ego {spd * 3.6:.0f} km/h", flush=True)
                if s["kind"] == "bike_occluded":
                    a0.enable_constant_velocity(carla.Vector3D(4.5, 0.0, 0.0))
                elif s["kind"] == "scooter_cutin":
                    a0.enable_constant_velocity(carla.Vector3D(6.0, 0.0, 0.0))
                if s["kind"] == "moto_cross":
                    a0.enable_constant_velocity(carla.Vector3D(5.0, 0.0, 0.0))
                elif s["kind"] == "bike_slow":
                    a0.enable_constant_velocity(carla.Vector3D(3.0, 0.0, 0.0))
        # 지표: 돌발 주체(actors[0])와 ego 의 최소 이격(중심거리 − 반폭들), 최소 TTC, 충돌(이격 < 0.2 m), 정지
        try:
            al = a0.get_location(); bb = a0.bounding_box.extent; eb = ego.bounding_box.extent
            gap = al.distance(el) - math.hypot(eb.x, eb.y) * 0.75 - max(bb.x, bb.y)
            s["min_gap"] = min(s["min_gap"], gap)
            if gap < 0.2 and not s["collided"]: s["collided"] = True; s["v_impact"] = spd
            if s["go"] and spd > 0.3:
                fwd_ = ego.get_transform().get_forward_vector(); ahead = (al.x - el.x) * fwd_.x + (al.y - el.y) * fwd_.y
                if ahead > 0: s["min_ttc"] = min(s["min_ttc"], max(gap, 0.0) / spd)
            if s["go"] and spd < 0.3: s["stopped"] = True
        except RuntimeError:
            pass
        if s["go"]:
            if s["kind"] == "ped_occluded":
                v = s["dir"]
                a0.apply_control(carla.WalkerControl(carla.Vector3D(v.x, v.y, 0.0), 2.8))
            elif s["kind"] in ("bike_occluded", "scooter_cutin") and time.time() - s["t_go"] > 8.0:
                a0.disable_constant_velocity()
            if s["kind"] == "ped_dart":
                v = s["dir"]
                a0.apply_control(carla.WalkerControl(carla.Vector3D(v.x, v.y, 0.0), 2.2))
            elif s["kind"] == "moto_cross" and time.time() - s["t_go"] > 12.0:
                a0.disable_constant_velocity()
        # 종료: ego 가 지나감(앞쪽 기준 뒤로 40 m) 또는 시간 초과
        fwd = ego.get_transform().get_forward_vector()
        behind = (s["loc"].x - el.x) * fwd.x + (s["loc"].y - el.y) * fwd.y < -40.0
        if behind or time.time() - s["t0"] > 120.0:
            self.clear("passed" if behind else "timeout")

    def clear(self, why=""):
        if self.active is None:
            return
        ids = [a.id for a in self.active["actors"]]
        for a in self.active["actors"]:
            try:
                if a.type_id.startswith("vehicle."):
                    a.disable_constant_velocity()
            except RuntimeError:
                pass
        self.client.apply_batch([carla.command.DestroyActor(i) for i in ids])
        s = self.active; f = "logs/scenario_results.csv"; new_ = not os.path.exists(f)
        with open(f, "a") as fh:
            if new_: fh.write("time,map,tag,kind,x,y,result,triggered,v_trig_kmh,d_trig_m,avoidable,min_gap_m,min_ttc_s,collided,v_impact_kmh,stopped,duration_s\n")
            fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')},{os.environ.get('SCEN_MAP', '')},{os.environ.get('SCEN_TAG', '')},{s['kind']},{s['loc'].x:.1f},{-s['loc'].y:.1f},{why},{int(s['go'])},"
                     f"{(s['v_trig'] or 0) * 3.6:.1f},{s.get('d_trig', 0):.1f},{int(s['avoidable'])},{s['min_gap']:.2f},{min(s['min_ttc'], 99):.2f},{int(s['collided'])},{s['v_impact'] * 3.6:.1f},{int(s['stopped'])},{time.time() - s['t0']:.0f}\n")
        print(f"scenario {s['kind']} cleared ({why}) min_gap {s['min_gap']:.2f} m, min_ttc {min(s['min_ttc'], 99):.2f} s, collided {s['collided']}, stopped {s['stopped']}", flush=True)
        self.active = None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=os.environ.get("CARLA_HOST", "localhost"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("CARLA_PORT", 2000)))
    ap.add_argument("--types", default=",".join(ALL))
    ap.add_argument("--gap", type=float, default=15.0, help="시나리오 사이 간격 (벽시계 s)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reps", type=int, default=0, help=">0 이면 종류마다 이 횟수만큼 하고 종료 (설정 비교 벤치마크)")
    a = ap.parse_args()
    kinds = [k for k in a.types.split(",") if k in ALL]
    rng = random.Random(a.seed)
    client = carla.Client(a.host, a.port)
    client.set_timeout(30.0)
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    signal.signal(signal.SIGINT, lambda *_: stop.append(1))
    run, k, last = None, 0, time.time()
    try:
        while not stop:
            time.sleep(0.5)
            try:
                world = client.get_world()
                if run is None or run.world.id != world.id:
                    world.wait_for_tick(5.0)
                    run = Runner(client, world, rng)
                egos = [v for v in world.get_actors().filter("vehicle.*") if v.attributes.get("role_name") == "ego_vehicle"]
                if not egos:
                    continue
                ego = egos[0]
                if run.active is not None:
                    run.update(ego)
                    last = time.time()
                    continue
                v = ego.get_velocity()
                if a.reps and k >= a.reps * len(kinds):
                    print("benchmark done", flush=True); break
                if time.time() - last > a.gap and math.hypot(v.x, v.y) > 2.0:
                    if run.start(kinds[k % len(kinds)], ego):
                        k += 1
            except RuntimeError as e:
                print("scenario error:", e, flush=True)
                if run is not None:
                    run.active = None
    finally:
        if run is not None:
            run.clear("exit")


if __name__ == "__main__":
    main()
