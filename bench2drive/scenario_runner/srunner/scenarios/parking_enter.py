#!/usr/bin/env python
# 수정(2026-11-20): 새 파일 — 자차가 경로 끝에서 오른쪽(또는 왼쪽) 주차 차선의 빈 슬롯에 **평행 주차**하는 시나리오(ParkingEnter).
#   사용자 지시 "real CARLA simulator 에 parking scenario 가 필요하다". 기존 ParkingExit(주차 상태에서 빠져나오기)의 반대 방향.
#   동작:
#     - 경로 XML 의 시나리오 요소에서 슬롯 자세(slot_x/y/z/yaw, CARLA 좌표·도)와 자유 길이·폭을 읽는다(tools/b2d_parking/make_parking_routes.py 가 만든다).
#       이웃 주차차는 leaderboard 가 세우는 정적 주차차(parked_vehicles 목록)를 그대로 쓰므로 여기서 차를 더 만들지 않는다(spawn_neighbors=0 기본).
#     - 트리거되면 블랙보드에 PARKING_TARGET_SLOT(슬롯 자세·치수)을 올려 에이전트(team_code/hipad_b2d_parking_agent.py)가 "슬롯 인식" 입력으로 쓰게 하고,
#       AC_HoldRouteCompletion=True 로 경로 완료 판정을 보류한다(atomic_criteria.RouteCompletionTest 의 게이트) — 그렇지 않으면 슬롯 옆을
#       지나는 순간(마지막 경로점 10 m 이내) 경로가 끝나 주차 조종을 평가할 수 없다.
#     - 자차가 슬롯 안(종·횡·yaw 허용 오차)에 정지 상태로 stop_time 초 머물면 성공 → 보류 해제 → RouteCompletionTest 가 평소처럼 경로를 끝낸다.
#       scenario_timeout 안에 못 넣으면 ScenarioTimeout → ScenarioTimeoutTest 가 기존 SCENARIO_TIMEOUT 벌점(×0.7)을 기록하고 보류를 해제한다.
#     - 결과(최종 자세 오차·소요 시간·성공 여부)는 블랙보드 PARKING_RESULT 에 남긴다(에이전트가 저장).
#   주차 차선 위에 있는 동안 OutsideRouteLanesTest 는 주차 차선을 차선으로 인정하므로(_is_outside_driving_lanes) 벌점이 없다.
from __future__ import print_function

import math

import carla
import py_trees

from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
from srunner.scenariomanager.scenarioatomics.atomic_behaviors import ActorDestroy, ScenarioTimeout
from srunner.tools.background_manager import StopBackVehicles, StartBackVehicles   # 수정(2026-11-20): 자차 뒤 배경 차량 정지·재출발
from srunner.scenariomanager.scenarioatomics.atomic_criteria import CollisionTest, ScenarioTimeoutTest
from srunner.scenariomanager.scenarioatomics.atomic_trigger_conditions import AtomicCondition
from srunner.scenariomanager.timer import GameTime
from srunner.scenarios.basic_scenario import BasicScenario

# 수정(2026-11-20, 사용자 지시 "평행주차·후진주차 모두"): slot_type=perpendicular(직각 후진 주차) 지원 — 주차 차선 검사 생략(주차장은 OpenDRIVE 차선이 아님),
#   이웃 차는 슬롯 좌우(횡)로 세움, 블랙보드 payload 에 slot_type·장애물(이웃 차·연석 직사각형, CARLA 좌표) 포함.
PARKED_MESH_LEN, PARKED_MESH_WID = 4.9 * 0.9, 2.1 * 0.9      # leaderboard 정적 주차차 메시(scale 0.9) 근사 치수

SLOT_BB_KEY = "PARKING_TARGET_SLOT"
RESULT_BB_KEY = "PARKING_RESULT"
HOLD_BB_KEY = "AC_HoldRouteCompletion"


def _param(config, name, p_type, default):
    if name in config.other_parameters:
        return p_type(config.other_parameters[name]['value'])
    return default


class _SetBlackboard(py_trees.behaviour.Behaviour):
    """블랙보드 변수 여러 개를 한 번에 설정하고 SUCCESS."""

    def __init__(self, values, name="SetBlackboard"):
        super().__init__(name)
        self._values = values

    def update(self):
        bb = py_trees.blackboard.Blackboard()
        for k, v in self._values.items():
            bb.set(k, v(), overwrite=True) if callable(v) else bb.set(k, v, overwrite=True)
        return py_trees.common.Status.SUCCESS


class ParkedInSlot(AtomicCondition):
    """자차 차체 중심이 슬롯 허용 오차 안에 있고 속도 < stop_speed 가 duration 초 이어지면 SUCCESS."""

    def __init__(self, actor, slot_transform, lon_tol, lat_tol, yaw_tol_deg, stop_speed, duration, name="ParkedInSlot"):
        super().__init__(name)
        self._actor = actor
        self._slot = slot_transform
        self._lon_tol, self._lat_tol, self._yaw_tol = lon_tol, lat_tol, math.radians(yaw_tol_deg)
        self._stop_speed, self._duration = stop_speed, duration
        self._since = None
        self.last = None
        self._start_time = None

    def initialise(self):
        self._start_time = GameTime.get_time()
        super().initialise()

    def errors(self):
        tr = CarlaDataProvider.get_transform(self._actor)
        if tr is None:
            return None
        f = self._slot.get_forward_vector()
        dx, dy = tr.location.x - self._slot.location.x, tr.location.y - self._slot.location.y
        lon = dx * f.x + dy * f.y
        lat = -dx * f.y + dy * f.x          # CARLA(왼손) 좌표에서의 좌측 성분 부호는 반대지만 허용 오차는 대칭
        yaw = math.radians(tr.rotation.yaw - self._slot.rotation.yaw)
        yaw = (yaw + math.pi) % (2 * math.pi) - math.pi
        v = CarlaDataProvider.get_velocity(self._actor)
        return dict(lon=lon, lat=lat, yaw_deg=math.degrees(yaw), speed=v)

    def update(self):
        e = self.errors()
        if e is None:
            return py_trees.common.Status.RUNNING
        self.last = e
        inside = abs(e["lon"]) <= self._lon_tol and abs(e["lat"]) <= self._lat_tol and abs(math.radians(e["yaw_deg"])) <= self._yaw_tol
        now = GameTime.get_time()
        if inside and e["speed"] < self._stop_speed:
            self._since = now if self._since is None else self._since
            if now - self._since >= self._duration:
                return py_trees.common.Status.SUCCESS
        else:
            self._since = None
        return py_trees.common.Status.RUNNING

    def elapsed(self):
        return None if self._start_time is None else GameTime.get_time() - self._start_time


class _LogSpawnedMeshes(py_trees.behaviour.Behaviour):
    """수정(2026-11-20, 검토 권고): 슬롯 공개 시점에 슬롯 축 ±window·횡 2 m 안에 실제로 서 있는 정적 주차차(static.prop.mesh) 수를 기록한다 —
    장애물 목록(parked_vehicles 원본)과 세계가 일치하는지 확인용(parking_slots 10 m 억제·전역 목록 고갈 재발 감지)."""

    def __init__(self, slot_tr, window, n_listed, name="LogSpawnedMeshes"):
        super().__init__(name)
        self._tr, self._window, self._n_listed = slot_tr, window, n_listed

    def update(self):
        try:
            f = self._tr.get_forward_vector(); r = self._tr.get_right_vector(); sx, sy = self._tr.location.x, self._tr.location.y
            lons = []
            for a in CarlaDataProvider.get_world().get_actors().filter('static.prop.mesh'):
                loc = a.get_location(); lon = (loc.x - sx) * f.x + (loc.y - sy) * f.y; lat = (loc.x - sx) * r.x + (loc.y - sy) * r.y
                if abs(lon) <= self._window and abs(lat) <= 2.0:
                    lons.append(round(lon, 1))
            print(f"[parking-scenario] 슬롯 축 ±{self._window:.0f} m 안 실제 정적 주차차 {len(lons)} 대(장애물 목록 {self._n_listed} 대): {sorted(lons)}", flush=True)
        except Exception as e:                                   # 진단용 — 실패해도 시나리오는 진행
            print(f"[parking-scenario] 정적 주차차 집계 실패: {e}", flush=True)
        return py_trees.common.Status.SUCCESS


class ParkingEnter(BasicScenario):
    """
    경로 끝 부근의 빈 평행 주차 슬롯에 자차가 들어가는 시나리오. 경로 모드에서 경로의 마지막 시나리오로 둔다.
    트리거 지점은 슬롯보다 수십 m 앞의 경로점. 슬롯 자세는 XML 로 받는다.
    """

    def __init__(self, world, ego_vehicles, config, randomize=False, debug_mode=False, criteria_enable=True, timeout=180):
        self._world = world
        self._map = CarlaDataProvider.get_map()
        self.timeout = timeout
        self._scenario_timeout = _param(config, 'scenario_timeout', float, 150.0)
        self._direction = _param(config, 'direction', str, 'right')
        if self._direction not in ('left', 'right'):
            raise ValueError(f"'direction' 은 right|left — {self._direction}")
        self._slot_tr = carla.Transform(
            carla.Location(_param(config, 'slot_x', float, None), _param(config, 'slot_y', float, None), _param(config, 'slot_z', float, 0.0)),
            carla.Rotation(yaw=_param(config, 'slot_yaw', float, None)))
        if None in (self._slot_tr.location.x, self._slot_tr.location.y, self._slot_tr.rotation.yaw):
            raise ValueError("slot_x, slot_y, slot_yaw 는 필수")
        self._slot_length = _param(config, 'slot_length', float, 7.5)
        self._slot_width = _param(config, 'slot_width', float, 2.5)
        self._difficulty = _param(config, 'difficulty', str, 'n/a')
        self._lon_tol = _param(config, 'lon_tol', float, 0.6)
        self._lat_tol = _param(config, 'lat_tol', float, 0.4)
        self._yaw_tol_deg = _param(config, 'yaw_tol_deg', float, 8.0)
        self._stop_time = _param(config, 'stop_time', float, 2.0)
        self._spawn_neighbors = int(_param(config, 'spawn_neighbors', int, 0))       # 0 없음, 1 좌우(또는 앞뒤) 이웃, 2(직각) + 맞은편 열 3 대
        self._slot_type = _param(config, 'slot_type', str, 'parallel')
        if self._slot_type not in ('parallel', 'perpendicular'):
            raise ValueError(f"'slot_type' 은 parallel|perpendicular — {self._slot_type}")
        self._bay_pitch = _param(config, 'bay_pitch', float, 3.1)                   # 직각: 이웃 슬롯 간격(횡)
        self._aisle_width = _param(config, 'aisle_width', float, 6.0)               # 직각: 통로 폭(맞은편 열 위치)
        self._bp_attributes = {'base_type': 'car', 'generation': 2}
        if self._slot_type == 'parallel':
            # 슬롯이 실제 주차 차선 위인지(지도) 확인 — 경로 XML 생성 오류를 일찍 잡는다
            pwp = self._map.get_waypoint(self._slot_tr.location, project_to_road=True, lane_type=carla.LaneType.Parking)
            if pwp is None or pwp.transform.location.distance(self._slot_tr.location) > 1.5:
                raise ValueError(f"슬롯 {self._slot_tr.location} 근처(1.5 m)에 주차 차선이 없다")
        self._obstacles = []           # payload 용: dict(x, y, yaw_deg, length, width, kind) — CARLA 좌표
        self._parked_cond = None
        # 수정(2026-11-20): 블랙보드는 프로세스 전역 — 이전 경로의 슬롯·결과·보류 값을 지운다(트리거 전까지 "미공개" 상태여야 한다)
        _bb = py_trees.blackboard.Blackboard()
        for _k in (SLOT_BB_KEY, RESULT_BB_KEY):
            _bb.set(_k, None, overwrite=True)
        _bb.set(HOLD_BB_KEY, False, overwrite=True)
        super().__init__("ParkingEnter", ego_vehicles, config, world, debug_mode, criteria_enable=criteria_enable)
        # 수정(2026-11-20, hard 4 경로 폐루프 뒤): 평행 슬롯은 parking_slots 에 등록하지 않는다. route_scenario.spawn_parked_vehicles 는 등록 위치
        #   10 m 안의 정적 주차차 생성을 막으므로(max_scenario_distance=10), 등록하면 hard(이웃 ±5.6 m)뿐 아니라 easy(자유 길이 12.2~12.65 m, 이웃 ±8.3~8.5 m)
        #   슬롯의 이웃 주차차도 세워지지 않는다 — 지금까지의 평행 결과는 모두 "이웃 없는 도로" 조건이었다. 목표 슬롯은 목록에 없는 빈 자리라 등록하지
        #   않아도 그 자리에 정적 주차차가 생기지 않는다. 직각(Town04 주차장)은 목록에 없고 이웃을 직접 세우므로 그대로 둔다.
        #   (검토에서 드러난 둘째 원인: route_scenario 가 parked_vehicles 전역 리스트를 순회 중 삭제해 한 프로세스의 2번째 경로부터 목록이 고갈 —
        #   이것이 "장애물 목록에 연석만" 의 주원인. HIPAD_PV_LIST_COPY=1 로 route_scenario 에서 복사본을 쓰게 함.)
        if self._slot_type != 'parallel':
            self.parking_slots.append(self._slot_tr.location)

    def _initialize_actors(self, config):
        self._collect_static_obstacles()
        if not self._spawn_neighbors:
            return
        f = self._slot_tr.get_forward_vector()
        r = self._slot_tr.get_right_vector()
        poses = []
        if self._slot_type == 'parallel':
            # 선택: 정적 주차차 대신 실제 차량 두 대를 자유 길이 양 끝에 세운다(이웃 간격을 바꿔 보려는 실험용)
            for sgn in (+1.0, -1.0):
                poses.append((sgn * (self._slot_length / 2 + 2.6), 0.0, 0.0))
        else:
            # 직각: 슬롯 좌우 이웃(횡 ±bay_pitch), spawn_neighbors>=2 면 맞은편 열(통로 건너, 마주 보는 방향) 3 대
            for sgn in (+1.0, -1.0):
                poses.append((0.0, sgn * self._bay_pitch, 0.0))
            if self._spawn_neighbors >= 2:
                for k in (-1.0, 0.0, 1.0):
                    poses.append((self._slot_length + self._aisle_width, k * self._bay_pitch, 180.0))
        for lon, lat, dyaw in poses:
            loc = carla.Location(self._slot_tr.location.x + lon * f.x + lat * r.x, self._slot_tr.location.y + lon * f.y + lat * r.y,
                                 self._slot_tr.location.z + 0.3)
            tr = carla.Transform(loc, carla.Rotation(yaw=self._slot_tr.rotation.yaw + dyaw))
            if self._slot_type != 'parallel' and self._level_car_near(loc):   # 수정(2026-11-20): 지도에 박힌 정차 차량이 이미 그 자리에 있으면(장애물 목록에 있음) 세우지 않는다(직각만 — 평행 동작 불변, 검토 A)
                print(f"[parking-scenario] 이웃 자리 ({loc.x:.1f}, {loc.y:.1f}) 에 지도 정차 차량 있음 — 생성 생략", flush=True)
                continue
            actor = CarlaDataProvider.request_new_actor('vehicle.*', tr, rolename='scenario no lights', attribute_filter=self._bp_attributes)
            if actor is None:
                raise ValueError("이웃 주차차를 세울 수 없다")
            actor.set_simulate_physics(False)
            self.other_actors.append(actor)
            self.parking_slots.append(tr.location)
            ext = actor.bounding_box.extent
            self._obstacles.append(dict(x=loc.x, y=loc.y, yaw_deg=tr.rotation.yaw, length=2 * ext.x, width=2 * ext.y, kind='vehicle'))

    def _collect_level_obstacles(self, radius=45.0):
        """수정(2026-11-20, Town04 직각 2차 폐루프 뒤): 직각 주차장은 OpenDRIVE 밖이라 계획기가 지형을 모른다 — 2차에서 세 경로가 주차장 남쪽 울타리
        (y≈−241.5, 입구 x 276~295 만 트임)와 충돌했고, 세 경로는 지도에 박힌 정차 차량(예: 3 열 3 번 베이)이 있는 자리에 이웃을 세우려다 실패했다.
        세계의 수준 지형 상자(get_level_bbs: 울타리·차량·기둥)를 슬롯 반경 radius 안에서 장애물로 넣는다(보도 연석 8 cm 는 넘어야 하므로 제외)."""
        world = CarlaDataProvider.get_world()
        sx, sy = self._slot_tr.location.x, self._slot_tr.location.y
        n0 = len(self._obstacles)
        n_kind = {}
        for label, kind in ((carla.CityObjectLabel.Fences, 'fence'), (carla.CityObjectLabel.Car, 'vehicle'),
                            (carla.CityObjectLabel.Truck, 'vehicle'), (carla.CityObjectLabel.Bus, 'vehicle'),
                            (carla.CityObjectLabel.Poles, 'pole')):
            try:
                bbs = world.get_level_bbs(label)
            except Exception as e:                                  # 구버전 API 등 — 진단만 남기고 진행
                print(f"[parking-scenario] get_level_bbs({label}) 실패: {e}", flush=True)
                continue
            for bb in bbs:
                l = bb.location
                if math.hypot(l.x - sx, l.y - sy) > radius or l.z - abs(bb.extent.z) > 2.5:   # 지면과 닿지 않는(밑면 높이 2.5 m 위) 상자는 제외(검토 A: extent 부호 무관)
                    continue
                ex, ey = abs(bb.extent.x), abs(bb.extent.y)
                if kind == 'pole':
                    ex, ey = min(ex, 0.3), min(ey, 0.3)                                   # 가로등은 기둥 밑동만(팔은 높이 4 m 위). 상자 중심=기둥은 양팔등 가정 —
                    print(f"[parking-scenario] 기둥 장애물 ({l.x:.1f}, {l.y:.1f}) 상자 길이 {2 * abs(bb.extent.x):.1f} m", flush=True)   # 단팔 마스트(신호등)는 중심이 기둥이 아니라 허상일 수 있어 좌표를 남긴다(검토 A)
                elif kind == 'fence':
                    ex, ey = max(ex, 0.15), max(ey, 0.15)                                 # 울타리 상자는 두께 4 cm — 점유 격자(5 cm)에 안 잡힐 수 있어 0.3 m 로 두껍게(재현 검증값), 축 무관
                self._obstacles.append(dict(x=l.x, y=l.y, yaw_deg=bb.rotation.yaw, length=2 * max(ex, 0.05), width=2 * max(ey, 0.05), kind=kind))
                n_kind[kind] = n_kind.get(kind, 0) + 1
        print(f"[parking-scenario] 수준 지형 장애물 {len(self._obstacles) - n0} 개(반경 {radius:.0f} m) 종류별 {n_kind}", flush=True)

    def _level_car_near(self, loc, dist=2.0):
        for o in self._obstacles:
            if o['kind'] == 'vehicle' and math.hypot(o['x'] - loc.x, o['y'] - loc.y) < dist:
                return True
        return False

    def _collect_static_obstacles(self):
        """평행: leaderboard 가 세우는 정적 주차차 목록(parked_vehicles)에서 슬롯 축 ±(자유길이/2+35 m)·횡 2 m 안의 차와, 차선 반대쪽 가장자리(연석)를 장애물로."""
        if self._slot_type != 'parallel':
            self._collect_level_obstacles()
            return
        # 수정(2026-11-20, RS 계획기 폐루프 90004·90104 실패 뒤): 수집 범위를 ±(L/2+6) → ±(L/2+35)(넘겨받기 거리 30 m 포함)로 넓힌다.
        #   이전엔 슬롯 앞뒤 6 m 밖의 정적 주차차(static.prop.mesh)가 목록에 없어 계획기가 슬롯 18~24 m 앞에서 주차 차선 쪽으로 비껴 들어가는
        #   경유 자세를 골랐고 거기 선 주차차와 충돌했다(두 경로 모두 정적 메시 충돌 뒤 정지·시간 초과). 목록에 없는 구간은 실제로도 비어 있으므로
        #   (자유 길이도 같은 목록의 간격에서 잰 값) 띠 같은 가상 장애물은 두지 않는다 — 가상 띠는 좁은 슬롯 계획을 불필요하게 다단계로 만든다(재현 확인).
        band_len = 35.0
        try:
            import leaderboard.utils.parked_vehicles as PV
            town = CarlaDataProvider.get_map().name.split('/')[-1]
            lst = getattr(PV, town, [])
        except Exception:
            lst = []
        f = self._slot_tr.get_forward_vector(); r = self._slot_tr.get_right_vector()
        sx, sy = self._slot_tr.location.x, self._slot_tr.location.y
        for e in lst:
            x, y = e['location'][0], e['location'][1]
            lon = (x - sx) * f.x + (y - sy) * f.y; lat = (x - sx) * r.x + (y - sy) * r.y
            if abs(lon) <= self._slot_length / 2 + band_len and abs(lat) <= 2.0:
                self._obstacles.append(dict(x=x, y=y, yaw_deg=e['rotation'][1], length=PARKED_MESH_LEN, width=PARKED_MESH_WID, kind='vehicle'))
        # 연석: 슬롯의 차선 반대쪽 가장자리를 따라 L+70 m 직선(폭 0.3) — direction=right 면 CARLA 오른손 벡터(+r) 쪽이 바깥
        out = 1.0 if self._direction == 'right' else -1.0
        cx = sx + out * (self._slot_width / 2 + 0.15) * r.x; cy = sy + out * (self._slot_width / 2 + 0.15) * r.y
        self._obstacles.append(dict(x=cx, y=cy, yaw_deg=self._slot_tr.rotation.yaw, length=self._slot_length + 2 * band_len, width=0.3, kind='curb'))   # 수정(2026-11-20): 주차차 창과 같은 길이

    def _slot_payload(self):
        return dict(x=self._slot_tr.location.x, y=self._slot_tr.location.y, z=self._slot_tr.location.z,
                    yaw_deg=self._slot_tr.rotation.yaw, length=self._slot_length, width=self._slot_width,
                    side=self._direction, difficulty=self._difficulty, name=self.config.name, slot_type=self._slot_type,
                    obstacles=list(self._obstacles),
                    lon_tol=self._lon_tol, lat_tol=self._lat_tol, yaw_tol_deg=self._yaw_tol_deg, stop_time=self._stop_time,
                    announced_game_time=GameTime.get_time())

    def _result_payload(self, success):
        def f():
            e = self._parked_cond.last if self._parked_cond is not None else None
            return dict(name=self.config.name, success=bool(success), final=e, elapsed=self._parked_cond.elapsed() if self._parked_cond else None,
                        difficulty=self._difficulty, slot_length=self._slot_length, slot_type=self._slot_type)
        return f

    def _create_behavior(self):
        """
        트리거 → (슬롯 공개 + 완료 보류) → [슬롯 안 정지 | 시간 초과] → 보류 해제 + 결과 기록 → (이웃 차 제거)
        """
        seq = py_trees.composites.Sequence(name="ParkingEnter")
        seq.add_child(_SetBlackboard({SLOT_BB_KEY: self._slot_payload, HOLD_BB_KEY: True}, name="AnnounceSlot"))
        if self._slot_type == 'parallel':
            seq.add_child(_LogSpawnedMeshes(self._slot_tr, self._slot_length / 2 + 35.0, len([o for o in self._obstacles if o['kind'] == 'vehicle'])))
        if self.route_mode:
            # 수정(2026-11-20, 경로 90102 뒤): 뒤따르던 배경 차량이 후진 S 자 중인 자차와 충돌(차량 충돌 벌점, 점수 60). 다른 도로 시나리오
            #   (VehicleOpensDoor 등)처럼 자차 뒤 배경 차량을 세워 두고(StopBackVehicles), 주차가 끝나면(또는 시간 초과) 다시 출발시킨다.
            seq.add_child(StopBackVehicles())
        self._parked_cond = ParkedInSlot(self.ego_vehicles[0], self._slot_tr, self._lon_tol, self._lat_tol, self._yaw_tol_deg,
                                         stop_speed=0.1, duration=self._stop_time)
        race = py_trees.composites.Parallel(policy=py_trees.common.ParallelPolicy.SUCCESS_ON_ONE, name="ParkOrTimeout")
        parked = py_trees.composites.Sequence(name="Parked")
        parked.add_child(self._parked_cond)
        parked.add_child(_SetBlackboard({RESULT_BB_KEY: self._result_payload(True)}, name="RecordSuccess"))
        timeout = py_trees.composites.Sequence(name="TimedOut")
        timeout.add_child(ScenarioTimeout(self._scenario_timeout, self.config.name))
        timeout.add_child(_SetBlackboard({RESULT_BB_KEY: self._result_payload(False)}, name="RecordTimeout"))
        race.add_child(parked)
        race.add_child(timeout)
        seq.add_child(race)
        seq.add_child(_SetBlackboard({HOLD_BB_KEY: False}, name="ReleaseRouteCompletion"))
        if self.route_mode:
            seq.add_child(StartBackVehicles())
        for actor in self.other_actors:
            seq.add_child(ActorDestroy(actor))
        return seq

    def _create_test_criteria(self):
        criteria = [ScenarioTimeoutTest(self.ego_vehicles[0], self.config.name)]
        if not self.route_mode:
            criteria.append(CollisionTest(self.ego_vehicles[0]))
        return criteria

    def __del__(self):
        self.remove_all_actors()
