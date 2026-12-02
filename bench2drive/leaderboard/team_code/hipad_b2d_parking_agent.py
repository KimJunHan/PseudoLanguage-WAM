# 수정(2026-11-20): 새 파일 — 주차 래퍼 에이전트. 학습 플래너(기반 에이전트)가 평소처럼 운전하다가, 시나리오 ParkingEnter 가 블랙보드에
#   올린 주차 슬롯(PARKING_TARGET_SLOT = 실차의 "슬롯 인식/HD 지도" 입력에 해당)이 가까워지면 규칙 기반 평행 주차 모듈
#   (ros2/.../hipad_ros2/core/parking_maneuver.py, ROS2 parking_node 와 공용)이 제어를 넘겨받아 슬롯에 넣는다.
#   기반 에이전트는 PARKING_BASE_AGENT 환경변수(모듈 이름, 기본 hipad_b2d_laq_teacher_agent)로 고른다 — 그 모듈의 get_entry_point() 클래스를 상속.
#   좌표: 조종 모듈은 오른손 좌표(x 앞, y 왼쪽, yaw 반시계). CARLA → 오른손: y 와 yaw 부호 반전. 조향: 모듈 양수 = 왼쪽, CARLA 양수 = 오른쪽.
#   자세 출처: 기반 에이전트와 같은 GPS(차 중심에서 x=-1.4 m 뒤) + IMU 나침반. GPS 점을 차 중심으로 옮겨서 쓴다.
#   기록: save_path/parking_log.json (틱별 자세·명령), parking_result.json (시나리오 판정 PARKING_RESULT + 모듈 최종 오차).
# 수정(2026-11-20, 1차 건식 실행 뒤): 자차 세계 좌표를 기반 에이전트의 gps_to_location 으로 구하면 안 된다 — 기반 에이전트는 lat_ref/lon_ref 를
#   fsolve 로 '첫 경로점이 (0, y)' 가 되게 풀어(경고 "not making good progress") 경로 추종엔 일관되지만 세계 좌표가 아니다(1차 실행: x≈0.1 vs 실제 987.1
#   → 슬롯 횡거리 ≈990 m 로 넘겨받기 조건이 영원히 거짓, 자차는 경로 끝을 지나쳐 InRouteTest 실패). 그래서 leaderboard 가 경로 GPS 를 만들 때 쓴
#   지도 geoReference(_get_latlon_ref, Town12·13 은 lat_0=lon_0=0)로 정확히 역변환한다(gps_to_world). 지도를 못 읽으면 자차 변환(진값)으로 대체하고 경고.
#   접근 구간 진단: 슬롯 공개 뒤 10 틱마다 자세·슬롯 좌표(sx, sy, dyaw)를 parking_log.json 의 approach 에 남기고 40 틱마다 한 줄 출력.
import importlib
import json
import math
import os
import sys
import time

import carla
import cv2
import numpy as np
import py_trees

_R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
_CORE = os.path.join(_R, "ros2", "hipad_ros2_ws", "src", "hipad_ros2")
if _CORE not in sys.path:
    sys.path.insert(0, _CORE)
from hipad_ros2.core import parking_maneuver as PM   # noqa: E402

_BASE_MOD = os.environ.get("PARKING_BASE_AGENT", "hipad_b2d_laq_teacher_agent")
_base_module = importlib.import_module(_BASE_MOD)
_BaseAgent = getattr(_base_module, _base_module.get_entry_point())

SLOT_BB_KEY = "PARKING_TARGET_SLOT"
RESULT_BB_KEY = "PARKING_RESULT"
GPS_FORWARD_OFFSET = 1.4          # GPS 센서는 차 중심에서 1.4 m 뒤(sensors(): x=-1.4)


def get_entry_point():
    return 'ParkingWrapperAgent'


_EARTH_RADIUS_EQUA = 6378137.0
RECORD_CAMS = ('CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT', 'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT', 'bev')


def record_frame(frames_dir, idx, input_data, meta, scale=0.5, quality=90):
    """수정(2026-11-20, 학습 기반 주차 데이터): 6 카메라 + 상공(bev) 영상을 JPEG 로, 메타(자세·슬롯·제어)를 frames.jsonl 한 줄로 저장.
    영상은 scale 배(1600×900 → 800×450; 상공 512×512 는 그대로)로 줄여 저장한다(학습 입력 256×256 이므로 충분). 반환: 저장한 카메라 수."""
    os.makedirs(frames_dir, exist_ok=True)
    n = 0
    for cam in RECORD_CAMS:
        if cam not in input_data:
            continue
        img = input_data[cam][1][:, :, :3]            # CARLA BGRA → BGR (cv2 저장은 BGR 그대로)
        if cam != 'bev' and scale != 1.0:
            img = cv2.resize(img, (int(img.shape[1] * scale), int(img.shape[0] * scale)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(os.path.join(frames_dir, f"{idx:05d}_{cam}.jpg"), np.ascontiguousarray(img), [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        n += 1
    with open(os.path.join(frames_dir, "frames.jsonl"), "a") as f:
        f.write(json.dumps(dict(idx=idx, **meta)) + "\n")
    return n


def gps_to_world(lat_ref, lon_ref, lat, lon):
    """leaderboard route_manipulation._location_to_gps 의 정확한 역변환 → CARLA 세계 (x, y)."""
    scale = math.cos(lat_ref * math.pi / 180.0)
    my = math.log(math.tan((lat + 90.0) * math.pi / 360.0)) * (_EARTH_RADIUS_EQUA * scale)
    mx = lon * (math.pi * _EARTH_RADIUS_EQUA * scale) / 180.0
    y = scale * _EARTH_RADIUS_EQUA * math.log(math.tan((90.0 + lat_ref) * math.pi / 360.0)) - my
    x = mx - scale * lon_ref * math.pi * _EARTH_RADIUS_EQUA / 180.0
    return x, y


class ParkingWrapperAgent(_BaseAgent):
    def setup(self, path_to_conf_file):
        super().setup(path_to_conf_file)
        self._apa = None
        self._apa_slot = None
        self._plans = []
        # 수정(2026-11-20, easy-7 일괄에서 발견): py_trees 블랙보드는 프로세스 전역이라 같은 leaderboard 프로세스의 이전 경로가 올린
        #   PARKING_TARGET_SLOT/PARKING_RESULT 가 남아 있다 → 다음 경로가 첫 틱에 옛 슬롯을 "공개됨"으로 읽어 새 슬롯을 끝까지 무시했고
        #   (90003: controller_final 비어 있음), 결과 파일엔 옛 경로(ParkingEnter_90002) 판정이 복사됐다. 에이전트 생성 시 지운다(시나리오 생성 시에도 지움).
        _bb = py_trees.blackboard.Blackboard()
        for _k in (SLOT_BB_KEY, RESULT_BB_KEY):
            _bb.set(_k, None, overwrite=True)
        self._apa_active = False
        self._apa_done = False
        self._apa_log = []
        self._apa_t0 = None
        self._result_written = False
        self.takeover_dist = float(os.environ.get("PARKING_TAKEOVER_DIST", "30"))     # 슬롯 중심까지(종 방향) 이 거리 안이면 넘겨받음
        self.takeover_lat = float(os.environ.get("PARKING_TAKEOVER_LAT", "5.0"))
        self.takeover_yaw_deg = float(os.environ.get("PARKING_TAKEOVER_YAW_DEG", "25"))
        # 수정(2026-11-20, 평행·직각 공용): PARKING_PLANNER=rs(기본: Reeds-Shepp+Hybrid A* 다구간 계획·추종, 장애물 인식) | twoarc(기존 2원호 평행 전용)
        self.planner_kind = os.environ.get("PARKING_PLANNER", "rs")
        self._veh = PM.VehicleParams()
        self._veh_from_sim = False
        self._geo = None                 # (lat_ref, lon_ref) 지도 geoReference — 수정(2026-11-20)
        self._use_truth_pose = False     # 지도를 못 읽을 때만 자차 변환(진값) 사용
        self._pose_checked = False
        self._approach_log = []
        # 수정(2026-11-20, 3차 실행 뒤): leaderboard(agent_wrapper.py)가 GNSS 에 σ 5e-6° ≈ 0.56 m 잡음을 강제 → 틱마다 위치가 ±1 m 뛰어
        #   후진 추종 조향이 요동(3차: 최종 yaw 21°). 속도계·나침반 주행거리와 융합하는 1차 필터(core.OdomGpsFilter)로 쓴다.
        self._pose_filter = PM.OdomGpsFilter(gain=float(os.environ.get("PARKING_GPS_GAIN", "0.03")))
        self._pose_raw_gps = None
        # 수정(2026-11-20, 학습 기반 주차 데이터): PARKING_RECORD=1 이면 슬롯 공개 뒤 접근·조종 전 구간을 10 Hz(2 틱마다)로 기록
        self._record = os.environ.get("PARKING_RECORD", "0") == "1"
        self._record_every = int(os.environ.get("PARKING_RECORD_EVERY", "2"))
        self._record_idx = 0
        self._record_tick = 0
        self._record_sensors_written = False
        self._last_pose = None
        print(f"[parking] 래퍼 활성 — 기반 에이전트 {_BASE_MOD}.{_BaseAgent.__name__}, takeover {self.takeover_dist} m", flush=True)

    # ---- 자세 ----
    def _ensure_geo_ref(self):
        """수정(2026-11-20): 지도 geoReference 로 GPS→세계 역변환 기준을 잡는다(기반 에이전트의 fsolve 기준은 세계 좌표가 아님)."""
        if self._geo is not None or self._use_truth_pose:
            return
        try:
            from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
            from srunner.tools.route_manipulation import _get_latlon_ref
            self._geo = tuple(float(v) for v in _get_latlon_ref(CarlaDataProvider.get_world()))
            print(f"[parking] 지도 GPS 기준 lat_ref={self._geo[0]} lon_ref={self._geo[1]} (geoReference)", flush=True)
        except Exception as e:
            self._use_truth_pose = True
            print(f"[parking] ⚠ 지도 geoReference 를 못 읽어 자차 변환(진값)으로 자세를 잡는다: {e}", flush=True)

    def _truth_pose(self):
        from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
        tr = CarlaDataProvider.get_hero_actor().get_transform()
        return float(tr.location.x), float(tr.location.y), math.radians(float(tr.rotation.yaw))

    def _ego_pose_rh(self, input_data):
        compass = input_data['IMU'][1][-1]
        if math.isnan(compass):
            compass = self._last_compass if getattr(self, "_last_compass", None) is not None else 0.0
        self._last_compass = compass
        self._ensure_geo_ref()
        yaw_rh = -compass + math.pi / 2
        if self._use_truth_pose:
            cx, cy, cyaw = self._truth_pose()
            x_rh, y_rh, yaw_rh = cx, -cy, -cyaw
        else:
            lat, lon = (float(v) for v in input_data['GPS'][1][:2])
            px, py = gps_to_world(self._geo[0], self._geo[1], lat, lon)   # CARLA 세계 (GPS 센서 위치)
            x_rh, y_rh = px, -py
            x_rh += GPS_FORWARD_OFFSET * math.cos(yaw_rh)       # 센서 → 차 중심
            y_rh += GPS_FORWARD_OFFSET * math.sin(yaw_rh)
            self._pose_raw_gps = (x_rh, y_rh)
            v_signed = float(input_data['SPEED'][1]['speed'])     # 수정(2026-11-20, 4차 뒤): leaderboard 속도계는 전진 벡터 투영 = 부호 있음(후진 음수)
            x_rh, y_rh, _ = self._pose_filter.update(x_rh, y_rh, yaw_rh, v_signed, 1.0 / self.frame_rate)   # 수정(2026-11-20): GPS 잡음 필터
        if not self._pose_checked:                              # 1 회 점검: GPS 자세 vs 자차 변환(진값) — 개발 확인용 출력만
            self._pose_checked = True
            try:
                cx, cy, cyaw = self._truth_pose()
                print(f"[parking] 자세 점검: GPS→세계 ({x_rh:.2f}, {-y_rh:.2f}, yaw {math.degrees(-yaw_rh):.1f}°) vs 자차 변환 "
                      f"({cx:.2f}, {cy:.2f}, yaw {math.degrees(cyaw):.1f}°) 차이 {math.hypot(x_rh - cx, -y_rh - cy):.2f} m", flush=True)
            except Exception as e:
                print(f"[parking] 자세 점검 생략: {e}", flush=True)
        speed = float(input_data['SPEED'][1]['speed'])
        return x_rh, y_rh, yaw_rh, speed

    @staticmethod
    def _slot_rh(bb):
        yaw_rh = -math.radians(float(bb["yaw_deg"]))
        return PM.ParkingSlot(x=float(bb["x"]), y=-float(bb["y"]), yaw=yaw_rh, length=float(bb["length"]), width=float(bb["width"]),
                              side=bb.get("side", "right"))

    def _obstacles_rh(self):
        """시나리오 payload 의 장애물(CARLA 좌표: y 아래 +, yaw 시계 +) → 오른손 좌표 PM.Obstacle 목록."""
        out = []
        for o in self._apa_slot_raw.get("obstacles", []) or []:
            out.append(PM.Obstacle(x=float(o["x"]), y=-float(o["y"]), yaw=-math.radians(float(o["yaw_deg"])),
                                   length=float(o["length"]), width=float(o["width"]), kind=o.get("kind", "vehicle")))
        return out

    def _make_controller(self, slot_type):
        if self.planner_kind == "twoarc" and slot_type == "parallel":
            return PM.ParallelParkingController(self._apa_slot, self._veh, PM.ApaConfig())
        obs = self._obstacles_rh()
        n_kind = {}
        for o in obs:
            n_kind[o.kind] = n_kind.get(o.kind, 0) + 1
        print(f"[parking] RS 계획기: slot_type={slot_type} 장애물 {len(obs)} 개 종류별 {n_kind} 차량 앞 6 "      # 수정(2026-11-20, 검토 A): 지형 장애물이 앞에 와 이웃 차량이 로그에서 안 보이던 것
              f"{[(round(o.x,1), round(o.y,1), round(math.degrees(o.yaw)), o.kind) for o in obs if o.kind == 'vehicle'][:6]}", flush=True)
        return PM.RsParkingController(self._apa_slot, self._veh, PM.ApaConfig(), obstacles=obs,
                                      turn_radius=float(os.environ.get("PARKING_TURN_RADIUS", "5.0")), slot_type=slot_type)   # 수정(2026-11-20): 직각이면 통로 경유 후보

    def _read_vehicle_params(self):
        """가능하면 시뮬레이터 물리값(축거·최대 조향각·치수)을 읽는다. 실차에서는 yaml 로 준다."""
        try:
            from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
            hero = CarlaDataProvider.get_hero_actor()
            pc = hero.get_physics_control()
            wheels = pc.wheels
            raw = [(float(w.position.x), float(w.position.y), float(w.position.z)) for w in wheels[:4]]
            front = np.mean([[w.position.x, w.position.y] for w in wheels[:2]], axis=0) / 100.0
            rear = np.mean([[w.position.x, w.position.y] for w in wheels[2:4]], axis=0) / 100.0
            tr = hero.get_transform(); loc = tr.location; fwd = tr.get_forward_vector()
            wheelbase = float(np.hypot(*(front - rear)))
            # 수정(2026-11-20, 2차 실행 뒤): 2차 실행에서 hypot(loc−rear) 가 5,097 m 로 나와 조향 폭주 → 뒷바퀴축 중점을 자차 전진 벡터에 투영한
            #   값(뒤쪽 +)을 쓰고, 0.5~2.5 m 밖이면 축거/2 로 대체. 원시값은 로그에 남긴다(parking_log.json vehicle_raw).
            rear_off_proj = -float((rear[0] - loc.x) * fwd.x + (rear[1] - loc.y) * fwd.y)
            rear_off = rear_off_proj if 0.5 <= rear_off_proj <= 2.5 else wheelbase / 2.0
            self._veh_raw = dict(wheels_cm=raw, loc=(float(loc.x), float(loc.y), float(loc.z)), fwd=(float(fwd.x), float(fwd.y)),
                                 wheelbase=wheelbase, rear_off_proj=rear_off_proj, rear_off_used=rear_off)
            print(f"[parking] 차량 물리 원시값: {self._veh_raw}", flush=True)
            ext = hero.bounding_box.extent
            self._veh = PM.VehicleParams(wheelbase=wheelbase, max_steer=math.radians(float(wheels[0].max_steer_angle)),
                                         length=2 * ext.x, width=2 * ext.y, rear_axle_to_center=rear_off)
            self._veh_from_sim = True
        except Exception as e:   # 물리값을 못 읽으면 기본값(MKZ 근사)
            print(f"[parking] 차량 물리값 읽기 실패 → 기본값 사용: {e}", flush=True)

    # ---- 주 루프 ----
    def run_step(self, input_data, timestamp):
        bb = py_trees.blackboard.Blackboard()
        slot_bb = bb.get(SLOT_BB_KEY)
        if slot_bb is not None and self._apa_slot is None:
            self._apa_slot = self._slot_rh(slot_bb)
            self._apa_slot_raw = dict(slot_bb)
            print(f"[parking] 슬롯 공개: {slot_bb}", flush=True)

        if self._apa_slot is not None and not self._apa_done and getattr(self, "initialized", False):
            x, y, yaw, speed = self._ego_pose_rh(input_data)
            sx, sy = self._apa_slot.to_slot_frame(x, y)
            dyaw = PM.wrap_angle(yaw - self._apa_slot.yaw)
            if not self._apa_active:
                if int(self.step) % 10 == 0 and len(self._approach_log) < 2000:          # 수정(2026-11-20): 접근 진단
                    self._approach_log.append(dict(step=int(self.step), t=float(timestamp), x=x, y=y, yaw=yaw, speed=speed, sx=sx, sy=sy, dyaw=dyaw))
                    if int(self.step) % 40 == 0:
                        print(f"[parking] 접근: step {int(self.step)} sx={sx:.1f} sy={sy:.1f} dyaw={math.degrees(dyaw):.1f}° v={speed:.1f}", flush=True)
                slot_type = self._apa_slot_raw.get("slot_type", "parallel")
                if slot_type == "perpendicular" or self.planner_kind == "rs":
                    # RS 계획기는 자세 제약이 없다: 슬롯 중심까지 거리만 본다(직각은 통로/도로에서 슬롯이 옆·앞에 있음)
                    take = math.hypot(sx, sy) <= self.takeover_dist and (slot_type == "perpendicular" or (sx <= 2.0 and abs(sy) <= self.takeover_lat))
                else:
                    take = -self.takeover_dist <= sx <= 2.0 and abs(sy) <= self.takeover_lat and abs(dyaw) <= math.radians(self.takeover_yaw_deg)
                if take:
                    self._read_vehicle_params()
                    try:
                        self._apa = self._make_controller(slot_type)
                    except ValueError as e:          # 수정(2026-11-20): 치수 범위 밖이면 기본값으로
                        print(f"[parking] ⚠ 차량 치수 거부({e}) → 기본값(MKZ 근사) 사용", flush=True)
                        self._veh, self._veh_from_sim = PM.VehicleParams(), False
                        self._apa = self._make_controller(slot_type)
                    self._apa_tick = 0
                    self._apa_active = True
                    self._apa_t0 = timestamp
                    print(f"[parking] 주차 조종 시작: sx={sx:.2f} sy={sy:.2f} dyaw={math.degrees(dyaw):.1f}° v={speed:.2f} "
                          f"veh(wb={self._veh.wheelbase:.2f}, δmax={math.degrees(self._veh.max_steer):.0f}°, rear_off={self._veh.rear_axle_to_center:.2f}, sim={self._veh_from_sim})", flush=True)
            self._last_pose = (x, y, yaw, speed)
            if self._apa_active:
                ctrl = self._apa_step(input_data, timestamp, x, y, yaw, speed)
                self._maybe_record(input_data, timestamp, ctrl, phase=self._apa.phase if self._apa else "APA")
                return ctrl

        if self._apa_done:
            self._maybe_write_result()
            ctrl = carla.VehicleControl()
            ctrl.steer, ctrl.throttle, ctrl.brake, ctrl.hand_brake = 0.0, 0.0, 1.0, True
            return ctrl
        ctrl = super().run_step(input_data, timestamp)
        if self._apa_slot is not None and self._last_pose is not None:
            self._maybe_record(input_data, timestamp, ctrl, phase="DRIVE")      # 접근 구간(기반 에이전트 운전)도 기록
        return ctrl

    # ---- 학습 데이터 기록 ----
    def _maybe_record(self, input_data, timestamp, ctrl, phase):
        if not self._record:
            return
        self._record_tick += 1
        if (self._record_tick - 1) % self._record_every != 0:
            return
        try:
            frames_dir = str(self.save_path / 'parking_frames')
            if not self._record_sensors_written:
                with open(os.path.join(frames_dir if os.path.isdir(frames_dir) else str(self.save_path), 'parking_sensors.json'), 'w') as f:
                    json.dump(dict(sensors=self.sensors(), record_scale=0.5, slot=getattr(self, "_apa_slot_raw", None),
                                   vehicle=self._veh.__dict__, note="영상은 1600x900 의 0.5 배(800x450), 상공(bev) 512x512 원본; 좌표는 오른손(y, yaw 부호 반전된 CARLA)"), f)
                self._record_sensors_written = True
            x, y, yaw, speed = self._last_pose
            try:
                tx, ty, tyaw = self._truth_pose(); truth = dict(tx=tx, ty=-ty, tyaw=-tyaw)
            except Exception:
                truth = {}
            sx, sy = self._apa_slot.to_slot_frame(x, y)
            imu = input_data['IMU'][1]
            meta = dict(t=float(timestamp), phase=phase, x=x, y=y, yaw=yaw, speed=speed, **truth,
                        slot_sx=sx, slot_sy=sy, slot_dyaw=PM.wrap_angle(yaw - self._apa_slot.yaw),
                        gyro_z=float(imu[5]) if len(imu) > 5 else None, accel=[float(v) for v in imu[:3]],
                        steer=float(ctrl.steer), throttle=float(ctrl.throttle), brake=float(ctrl.brake), reverse=bool(ctrl.reverse), hand_brake=bool(ctrl.hand_brake))
            record_frame(frames_dir, self._record_idx, input_data, meta)
            self._record_idx += 1
        except Exception as e:
            if self._record_idx == 0:
                print(f"[parking] 기록 실패: {e}", flush=True)

    def _apa_step(self, input_data, timestamp, x, y, yaw, speed):
        # 수정(2026-11-20, 4차 뒤): leaderboard 속도계(sensor_interface._get_forward_speed)는 전진 벡터 투영이라 이미 부호가 있다(후진 음수).
        #   4차까지는 후진 명령 중 다시 부호를 뒤집어 양수로 만들었고, 그 값을 적분한 측위 필터가 후진 중 앞으로 가는 것으로 계산해
        #   종 1.4 m·횡 0.6 m 오차 → 2원호 추종 실패(끝 yaw 21°)·연석 접촉. 속도계 값을 그대로 쓴다.
        signed_speed = speed
        c = self._apa.step(x, y, yaw, signed_speed, 1.0 / self.frame_rate)
        self._apa_tick += 1                                   # 수정(2026-11-20): 기반 tick 을 건너뛰어 self.step 이 멈추므로 자체 계수
        ctrl = carla.VehicleControl()
        ctrl.steer = float(np.clip(-c.steer, -1.0, 1.0))      # 오른손(왼쪽 +) → CARLA(오른쪽 +)
        ctrl.throttle = float(np.clip(c.throttle, 0.0, 1.0))
        ctrl.brake = float(np.clip(c.brake, 0.0, 1.0))
        ctrl.reverse = bool(c.reverse)
        try:                                                   # 수정(2026-11-20): 진단용 진값(시뮬레이터 전용) — 필터 오차 측정
            tx, ty, tyaw = self._truth_pose(); truth = dict(tx=tx, ty=-ty, tyaw=-tyaw)
        except Exception:
            truth = {}
        self._apa_log.append(dict(step=int(self.step) + self._apa_tick, apa_tick=self._apa_tick, t=float(timestamp), phase=c.phase, x=x, y=y, yaw=yaw, speed=speed,
                                  gps_x=(self._pose_raw_gps or (None, None))[0], gps_y=(self._pose_raw_gps or (None, None))[1], **truth,
                                  steer=ctrl.steer, throttle=ctrl.throttle, brake=ctrl.brake, reverse=ctrl.reverse,
                                  sx=c.info.get("cx"), sy=c.info.get("cy"), ryaw_deg=math.degrees(c.info.get("ryaw", 0.0))))
        if len(self._apa_log) % 20 == 0:
            self._flush_log()
        if "plan" in c.info:
            pl = c.info["plan"]
            print(f"[parking] 계획: {None if pl is None else {k: (round(v, 2) if isinstance(v, float) else v) for k, v in pl.items() if k != 'via'}}", flush=True)
            self._plans.append(None if pl is None else {k: (v if not isinstance(v, tuple) else list(v)) for k, v in pl.items()})
        if c.done:
            self._apa_done = True
            self._apa_final = dict(c.info)
            self._apa_final["elapsed_s"] = float(timestamp - self._apa_t0)
            print(f"[parking] 조종 모듈 완료: {self._apa_final}", flush=True)
            self._flush_log()
            ctrl.hand_brake = True
        return ctrl

    def _flush_log(self):
        try:
            with open(self.save_path / 'parking_log.json', 'w') as f:
                json.dump(dict(slot=getattr(self, "_apa_slot_raw", None), vehicle=self._veh.__dict__, from_sim=self._veh_from_sim, vehicle_raw=getattr(self, "_veh_raw", None),
                               geo_ref=self._geo, truth_pose=self._use_truth_pose, approach=self._approach_log, ticks=self._apa_log), f)
        except Exception as e:
            print(f"[parking] 로그 저장 실패: {e}", flush=True)

    def _maybe_write_result(self):
        if self._result_written:
            return
        res = py_trees.blackboard.Blackboard().get(RESULT_BB_KEY)
        if res is not None and self._apa_slot_raw is not None and res.get("name") != self._apa_slot_raw.get("name"):
            res = None          # 수정(2026-11-20): 다른 시나리오(이전 경로)의 결과는 쓰지 않는다
        if res is None:
            return
        out = dict(scenario=res, controller_final=getattr(self, "_apa_final", None), wall_time=time.time())
        try:
            with open(self.save_path / 'parking_result.json', 'w') as f:
                json.dump(out, f, indent=1, ensure_ascii=False)
            self._result_written = True
            print(f"[parking] 결과 기록: {res}", flush=True)
        except Exception as e:
            print(f"[parking] 결과 저장 실패: {e}", flush=True)

    def destroy(self):
        self._flush_log()
        self._maybe_write_result()
        super().destroy()
