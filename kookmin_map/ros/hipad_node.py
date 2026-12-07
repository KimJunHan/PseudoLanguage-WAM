"""HiP-AD ROS 2 (Humble) 노드 — autoware_tensorrt_vad 와 같은 입력을 받아 Autoware 객체 메시지로 출력.

입력 (autoware_carla_interface 기본 토픽)
  /sensing/camera/CAM_*/image_raw (bgra8), /sensing/camera/CAM_*/camera_info,
  /localization/kinematic_state (nav_msgs/Odometry), TF base_link→CAM_*/camera_optical_link
출력
  ~/output/objects           autoware_perception_msgs/PredictedObjects (map, VAD 와 동일 형식, predicted_paths 없음)
  ~/output/detected_objects  autoware_perception_msgs/DetectedObjects  (base_link)

파라미터
  image_topic / camera_info_topic ({cam} 치환), kinematic_state_topic: 기본값은 Autoware CARLA 토픽
  calib_source: "tf" (조건 B, TF+camera_info 로 재계산) | "b2d_default" (조건 A, 학습 시 calib 고정)
  tf_mirror_y: True 면 base_link→camera_link TF 를 xz 평면 반사해 사용. autoware carla_sensor_kit 은
    calibration yaml 이 CARLA 좌표(y=오른쪽)라 ROS TF 에서 좌/우 측면 카메라가 뒤바뀌어 있다(실제 CARLA 센서는 정상).
  lite: 경량화 프리셋 full|S1|S2|S3|S4 (hipad_runner.LITE_PRESETS, 재학습 없음)
  wheelbase, score_threshold, device, jpeg_quality, sync_slop
  drive: True 면 HiP-AD planning head 출력으로 ego 를 직접 운전 (B2D agent 의 PID → /control/command/actuation_cmd).
    route/target_point/command 는 CARLA 지도로 생성(ros/carla_drive.py). Autoware planning/control 은 끄고 쓴다.
    carla_host, carla_port, route_seed, viewer(관찰 카메라 창 "HiP-AD view": GP·계획 waypoint, 박스·추적, 벡터맵. CARLA 창도 매 tick 추종)
    (sync_slop: CARLA 카메라 6대가 서로 다른 tick 에 찍혀 한 세트가 최대 0.1s 벌어지므로 0.1 권장)

실행 (컨테이너 안, CARLA+Autoware 기동 후):
  python ros/hipad_node.py --ros-args -p use_sim_time:=true -p calib_source:=tf \
      -r ~/output/objects:=/perception/object_recognition/objects
"""
import math
import os
import sys
import uuid

import cv2
import numpy as np
import rclpy
from message_filters import ApproximateTimeSynchronizer, Subscriber
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformListener

from geometry_msgs.msg import Point
from tier4_vehicle_msgs.msg import ActuationCommandStamped
from visualization_msgs.msg import Marker, MarkerArray

from autoware_adapi_v1_msgs.msg import LocalizationInitializationState
from autoware_adapi_v1_msgs.srv import InitializeLocalization
from rclpy.qos import DurabilityPolicy, QoSProfile

from autoware_perception_msgs.msg import (DetectedObject, DetectedObjectKinematics, DetectedObjects,
                                          ObjectClassification, PredictedObject, PredictedObjects, Shape)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import aw_convert  # noqa: E402
import calib  # noqa: E402
import carla_drive  # noqa: E402  (carla 모듈은 drive 모드에서만 import 됨)
from hipad_runner import LITE_PRESETS, HipadRunner  # noqa: E402

# 디버그 영상 박스 색 (BGR, Autoware rviz 객체 색과 비슷하게)
BOX_COLORS = {"car": (255, 200, 30), "van": (255, 200, 30), "truck": (255, 120, 30), "bus": (255, 120, 30),
              "pedestrian": (80, 80, 255), "bicycle": (0, 200, 255), "motorcycle": (0, 200, 255)}
BOX_EDGES = ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7))


def yaw_from_quat(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def to_bgr(msg):
    ch = {"bgra8": 4, "rgba8": 4, "bgr8": 3, "rgb8": 3}.get(msg.encoding)
    if ch is None:
        raise ValueError(f"unsupported encoding {msg.encoding}")
    img = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, :msg.width * ch]
    img = img.reshape(msg.height, msg.width, ch)[:, :, :3]
    if msg.encoding.startswith("rgb"):
        img = img[:, :, ::-1]
    return np.ascontiguousarray(img)


class HipadNode(Node):
    def __init__(self):
        super().__init__("hipad")
        p = self.declare_parameter
        self.calib_source = p("calib_source", "tf").value
        self.tf_mirror_y = p("tf_mirror_y", False).value
        self.wheelbase = p("wheelbase", aw_convert.DEFAULT_WHEELBASE).value
        self.score_thr = p("score_threshold", 0.3).value
        # 신호등은 작아서 0.3 기준으로는 정지선 0–9 m 에서야 잡힌다 → 신호등 클래스만 낮은 기준 (색 판정은 영상 HSV 로 별도)
        self.tl_score_thr = p("tl_score_threshold", 0.15).value
        # 보행자는 0.3 기준에서 12–25 m recall ≈ 0 (어른·어린이 모두, vru_check) → 보행자·자전거만 낮은 기준
        self.vru_score_thr = p("vru_score_threshold", 0.15).value
        self.map_thr = p("map_threshold", 0.3).value   # 벡터맵(차선) 출력 score 임계
        self.base_frame = p("base_frame", "base_link").value
        slop = p("sync_slop", 0.05).value
        device = p("device", "cuda:0").value
        jpeg_q = p("jpeg_quality", 20).value
        img_topic = p("image_topic", "/sensing/camera/{cam}/image_raw").value
        info_topic = p("camera_info_topic", "/sensing/camera/{cam}/camera_info").value
        odom_topic = p("kinematic_state_topic", "/localization/kinematic_state").value
        if self.calib_source not in ("tf", "b2d_default"):
            raise ValueError("calib_source must be 'tf' or 'b2d_default'")

        lite = p("lite", "full").value
        if lite not in LITE_PRESETS:
            raise ValueError(f"lite must be one of {list(LITE_PRESETS)}")
        self.runner = HipadRunner(device=device, jpeg_quality=jpeg_q, **LITE_PRESETS[lite])
        self.W, self.H = self.runner.aug["W"], self.runner.aug["H"]

        self.tf_buf = Buffer()
        self.tf_listener = TransformListener(self.tf_buf, self)
        self.cam_info = {}
        for c in calib.CAMERA:
            self.create_subscription(CameraInfo, info_topic.format(cam=c),
                                     lambda m, c=c: self.cam_info.__setitem__(c, m), 1)
        self.create_subscription(Odometry, odom_topic, self._odom_cb, 10)
        self.odom = None

        # depth 1: 추론(~0.25 s)이 카메라(20 Hz)보다 느리므로 큐에 쌓인 옛 프레임 대신 항상 최신 세트를 처리
        subs = [Subscriber(self, Image, img_topic.format(cam=c), qos_profile=1) for c in calib.CAMERA]
        self.sync = ApproximateTimeSynchronizer(subs, queue_size=2, slop=slop)
        self.sync.registerCallback(self._images_cb)

        self.pub_pred = self.create_publisher(PredictedObjects, "~/output/objects", 1)
        self.pub_det = self.create_publisher(DetectedObjects, "~/output/detected_objects", 1)
        # rviz 시각화 (autoware.rviz 의 RecognitionResultOnImage 패널 / 3D 뷰): 구독자가 있을 때만 생성
        self.debug_scale = p("debug_image_scale", 0.5).value
        self.pub_dbg_img = self.create_publisher(Image, "~/debug/image", 1)
        self.pub_dbg_6 = self.create_publisher(Image, "~/debug/image_6cam", 1)   # 6대 카메라 모자이크 (rviz HiP-AD 6 cams)
        self.pub_dbg_map = self.create_publisher(MarkerArray, "~/debug/map", 1)

        self.calib = calib.build() if self.calib_source == "b2d_default" else None
        self.t0 = None

        self.drive = p("drive", False).value
        if self.drive:
            import carla
            import carla_drive
            self.carla_drive = carla_drive
            cl = carla.Client(p("carla_host", os.environ.get("CARLA_HOST", "localhost")).value,
                              p("carla_port", int(os.environ.get("CARLA_PORT", 2000))).value)
            cl.set_timeout(20.0)
            self.world = cl.get_world()
            # 날씨: Town01 기본은 비(precipitation 40·wetness 80)라 차선 인식이 떨어진다. "keep" 이면 그대로.
            # interface 가 load_world 로 날씨를 초기화하므로 ego 를 찾은 뒤(_route_inputs)에 적용한다.
            w = p("weather", "ClearNoon").value
            self.weather = None if w == "keep" else getattr(carla.WeatherParameters, w)
            # 신호 주기(sim s): CARLA 기본 녹10·황3 은 4지 교차로 적색이 ~45 s 이고, sim 을 1/4 속도로 돌리면 실제 ~3 분
            # 기다리게 된다. 음수면 CARLA 기본 유지.
            self.tl_green, self.tl_yellow = p("tl_green", 6.0).value, p("tl_yellow", 2.0).value
            self.hold_until_t = -1.0
            self.route_seed = p("route_seed", 0).value
            self.use_viewer = p("viewer", True).value
            self.viewer = None
            self.ego, self.route = None, None
            self.driver = carla_drive.PidDriver()
            # HiP-AD 계획 위 보정 계층(차선 유지·곡선 속도·AEB·적색 신호). false 면 B2D agent 와 동일한 순수 모델 주행
            self.safety = carla_drive.SafetyLayer(cruise_kmh=p("cruise_kmh", 60.0).value,
                                                  max_kmh=p("max_kmh", 120.0).value) if p("safety", True).value else None
            self.pub_act = self.create_publisher(ActuationCommandStamped, "/control/command/actuation_cmd", 1)
            self.pub_viz = self.create_publisher(MarkerArray, "~/debug/plan", 1)
            self.n_frames = 0
            self.monitor, self.rng = None, __import__("random").Random(self.route_seed)
            self.t_off = 0.0              # 재스폰 시 HiP-AD 시간 점프(> instance bank max_time_interval 2s)로 temporal 초기화
            self.hold_until = 0.0         # 재스폰 직후 정지 유지 (sim time)
            self.need_init = False
            self.loc_state = 0
            self.n_respawn = 0
            qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
            self.create_subscription(LocalizationInitializationState, "/api/localization/initialization_state",
                                     lambda m: setattr(self, "loc_state", m.state), qos)
            self.init_cli = self.create_client(InitializeLocalization, "/api/localization/initialize")
        self.get_logger().info(f"HiP-AD ready (lite={lite}, calib_source={self.calib_source}, "
                               f"wheelbase={self.wheelbase})")

    # ---------------------------------------------------------------- inputs
    def _odom_cb(self, m):
        self.odom = m

    def _scale(self, cam):
        info = self.cam_info[cam]
        return self.W / info.width, self.H / info.height

    def _lookup(self, target, source):
        """4x4 (p_target = T @ p_source)."""
        tf = self.tf_buf.lookup_transform(target, source, Time()).transform
        t, q = tf.translation, tf.rotation
        return aw_convert.tf_to_matrix((t.x, t.y, t.z), (q.x, q.y, q.z, q.w))

    def _build_tf_calib(self):
        if any(c not in self.cam_info for c in calib.CAMERA):
            return None
        T, K = {}, {}
        for c in calib.CAMERA:
            info = self.cam_info[c]
            optical = info.header.frame_id
            try:
                if self.tf_mirror_y:
                    # base_link→camera_link 만 반사하고 camera_link→optical(고정 축 변환)은 그대로 합성
                    link = optical.replace("camera_optical_link", "camera_link")
                    T_bl = self._lookup(self.base_frame, link)
                    T_lo = self._lookup(link, optical)
                    T[c] = np.linalg.inv(aw_convert.mirror_link_pose(T_bl) @ T_lo)
                else:
                    T[c] = self._lookup(optical, self.base_frame)
            except Exception as e:  # noqa: BLE001
                self.get_logger().warn(f"TF {self.base_frame}->{optical} 없음: {e}",
                                       throttle_duration_sec=5.0)
                return None
            K[c] = np.array(info.k, dtype=np.float64).reshape(3, 3)
        sx, sy = self._scale(calib.CAMERA[0])
        cb = aw_convert.calib_from_tf(T, K, self.wheelbase, scale=(sx, sy))
        ref = calib.build()
        diff = {c: float(np.abs(cb["lidar2img"][c] - ref["lidar2img"][c]).max()) for c in calib.CAMERA}
        self.get_logger().info(f"TF calib 생성. B2D 기본 calib 대비 lidar2img max|Δ|: {diff}")
        return cb

    # ---------------------------------------------------------------- main
    def _images_cb(self, *msgs):
        if self.calib is None:
            self.calib = self._build_tf_calib()
            if self.calib is None:
                return
        stamp = msgs[0].header.stamp
        t = Time.from_msg(stamp).nanoseconds * 1e-9
        if self.t0 is None:
            self.t0 = t

        imgs = {}
        for c, m in zip(calib.CAMERA, msgs):
            img = to_bgr(m)
            if img.shape[1] != self.W or img.shape[0] != self.H:
                img = cv2.resize(img, (self.W, self.H))
            imgs[c] = img

        base_xy, base_yaw, speed = (0.0, 0.0), 0.0, 0.0
        if self.odom is not None:
            pp = self.odom.pose.pose
            base_xy, base_yaw = (pp.position.x, pp.position.y), yaw_from_quat(pp.orientation)
            speed = self.odom.twist.twist.linear.x
        ego_xy, ego_theta = aw_convert.ego_pose_from_base(base_xy, base_yaw, self.wheelbase)

        cmd, tp = 4, (0.0, 20.0)
        if self.drive:
            st = self._route_inputs()
            if st is None:
                return
            cmd, tp, speed = st
            # temporal(instance bank) 정렬용 ego 포즈: Autoware EKF 대신 CARLA 실제 포즈 (B2D agent 의 GPS/compass 와 동등).
            # EKF 는 재스폰·회전 시 지연/점프해 추적·벡터맵이 회전되어 보였다. 우수 좌표: y, yaw 부호 반전.
            etf = self.ego.get_transform()
            ego_xy, ego_theta = (etf.location.x, -etf.location.y), -math.radians(etf.rotation.yaw)
        out = self.runner.infer(imgs, self.calib, 0, ego_xy=ego_xy, ego_theta=ego_theta,
                                speed=speed, command=cmd, target_point=tp,
                                score_thr=min(self.score_thr, self.tl_score_thr, self.vru_score_thr), map_thr=self.map_thr,
                                timestamp=t - self.t0 + getattr(self, "t_off", 0.0))
        cls_thr = {"traffic_light": self.tl_score_thr, "pedestrian": self.vru_score_thr, "bicycle": self.vru_score_thr}
        keep = np.array([sc >= cls_thr.get(nm, self.score_thr)
                         for sc, nm in zip(out["scores"], out["names"])], bool)
        if len(keep) and not keep.all():
            for k in ("boxes", "scores", "labels"):
                out[k] = out[k][keep]
            out["names"] = [nm for nm, kp in zip(out["names"], keep) if kp]
        # 성능 진단: 추론 주기(sim s)와 지연(현재 sim 시각 − 영상 시각)
        now = self.get_clock().now().nanoseconds * 1e-9
        self._dt_sim = t - getattr(self, "_t_last", t)
        self._lat = now - t
        self._t_last = t
        self._front_img = imgs[calib.CAMERA[0]]
        objs = aw_convert.boxes_to_base(out["boxes"], self.wheelbase) if len(out["boxes"]) else []
        self._publish(stamp, objs, out, base_xy, base_yaw)
        self._publish_debug(stamp, imgs, out)
        if self.drive and "plan_temp" in out:
            self._actuate(stamp, t, out, speed, tp, cmd, len(objs))

    # ---------------------------------------------------------------- drive
    def _route_inputs(self):
        """CARLA ego 상태 → (command, target_point[lidar], speed)."""
        if self.ego is None:
            egos = [a for a in self.world.get_actors().filter("vehicle.*")
                    if a.attributes.get("role_name") == "ego_vehicle"]
            if not egos:
                self.get_logger().warn("CARLA ego_vehicle 없음", throttle_duration_sec=5.0)
                return None
            self.ego = egos[0]
            if self.weather is not None:
                self.world.set_weather(self.weather)
            if self.tl_green > 0:
                for tl in self.world.get_actors().filter("traffic.traffic_light"):
                    tl.set_green_time(self.tl_green)
                    tl.set_yellow_time(self.tl_yellow)
            # HD 맵 정보: 신호등이 있는 교차로 id (정지선 waypoint 에서 앞으로 진행해 처음 만나는 교차로)
            tlj = set()
            for tl in self.world.get_actors().filter("traffic.traffic_light"):
                for wp in tl.get_stop_waypoints():
                    for _ in range(20):
                        if wp.is_junction:
                            tlj.add(wp.get_junction().id)
                            break
                        n = wp.next(1.0)
                        if not n:
                            break
                        wp = n[0]
            self.carla_drive.CarlaRoute.tl_junctions = tlj
            self._stops = [(tl, wp) for tl in self.world.get_actors().filter("traffic.traffic_light")
                           for wp in tl.get_stop_waypoints()]
            # HD 맵 정지선 (road, lane, s): 경로 점이 정지선이면 표시 → SafetyLayer 가 실제 정지선에 선다
            self.carla_drive.CarlaRoute.stop_lines = [(wp.road_id, wp.lane_id, wp.s) for _, wp in self._stops]
            self.get_logger().info(f"signalized junctions: {len(tlj)}")
            self.monitor = self.carla_drive.EgoMonitor(self.world, self.ego)
            if self.use_viewer:
                self.viewer = self.carla_drive.ChaseViewer(self.world, self.ego)
            etf0 = self.ego.get_transform()
            self.route = self.carla_drive.CarlaRoute(self.world.get_map(), etf0.location, seed=self.route_seed,
                                                     start_yaw=etf0.rotation.yaw)
            self.get_logger().info(f"drive: ego id={self.ego.id} ({self.ego.type_id}), route seed={self.route_seed}")
        tf = self.ego.get_transform()
        T = np.array(tf.get_matrix())
        loc3 = [tf.location.x, tf.location.y, tf.location.z]
        tgt_w, cmd = self.route.update(loc3)
        if self.route.at_dead_end(loc3):                 # 막다른 길(사용자 지도) 끝 → 다음 제어 주기에 재스폰
            self._want_respawn = "dead end"
        if self.route.lost(loc3, T):                     # 경로 이탈(오회전 등) → 현재 위치·방향에서 재계획
            self.route = self.carla_drive.CarlaRoute(self.world.get_map(), tf.location, start_yaw=tf.rotation.yaw,
                                                     seed=self.rng.randrange(1 << 30))
            tgt_w, cmd = self.route.update(loc3)
            self.get_logger().info("route re-planned")
        tp = calib.carla_to_lidar(T, [tgt_w])[0][:2].astype(np.float32)
        v = self.ego.get_velocity()
        speed = math.hypot(v.x, v.y)
        self._tf_now, self._tgt_w, self._cmd = T, tgt_w, cmd
        return cmd, tp, speed

    def _do_respawn(self, t, why):
        sp = self.carla_drive.respawn(self.world, self.ego, self.rng)
        self.n_respawn += 1
        self.route = self.carla_drive.CarlaRoute(self.world.get_map(), sp.location,
                                                 seed=self.route_seed + self.n_respawn, start_yaw=sp.rotation.yaw)
        self.driver = self.carla_drive.PidDriver()
        self.monitor.reset(t)
        self.t_off += 10.0
        self.hold_until, self.need_init = t + 2.0, True
        self.get_logger().warn(f"respawn #{self.n_respawn}: {why} → ({sp.location.x:.0f},{sp.location.y:.0f})")

    def _gate(self, t):
        """주행 가능 여부. 재스폰 후 정지 → localization 재초기화(GNSS) 요청 → INITIALIZED 대기."""
        if t < self.hold_until:
            return False, "hold"
        if self.need_init:
            if self.init_cli.service_is_ready():
                self.init_cli.call_async(InitializeLocalization.Request())
                self.need_init = False
                self.loc_state = 0
                self.hold_until = t + 1.0
            return False, "init-loc"
        if self.loc_state != LocalizationInitializationState.INITIALIZED:
            return False, f"wait-loc({self.loc_state})"
        return True, "drive"

    def _gt_light(self):
        """진단: ego 차로 앞 정지선(70 m 안)에 걸린 신호의 CARLA 실제 상태."""
        try:
            tf = self.ego.get_transform()
            ewp = self.world.get_map().get_waypoint(tf.location)
            f = tf.get_forward_vector()
            best = None
            for tl, wp in getattr(self, "_stops", []):
                if wp.road_id != ewp.road_id or wp.lane_id != ewp.lane_id:
                    continue
                d = (wp.transform.location.x - tf.location.x) * f.x + (wp.transform.location.y - tf.location.y) * f.y
                if -3 < d < 70 and (best is None or d < best[1]):
                    best = (tl, d)
            return "none" if best is None else f"{best[0].get_state()}@{best[1]:.0f}m"
        except RuntimeError:
            return "err"

    def _actuate(self, stamp, t, out, speed, tp, cmd, n_obj):
        steer, thr, brk, v_des = self.driver(out["plan_temp"], out["plan_spat"], speed, tp)
        if self.safety is not None:
            L, junc = self.route.ahead(self._tf_now)
            steer, thr, brk = self.safety(L, junc, speed, out, steer, thr, brk,
                                          self._front_img, self.calib["lidar2img"][calib.CAMERA[0]],
                                          T=self._tf_now, t=t)
            if any(k in self.safety.state for k in ("RED", "GREEN", "sig?")):   # 진단 전용(제어 미사용): 내 차로 신호 GT
                self.safety.state += f"[gt={self._gt_light()}]"
                with open("logs/tl_diag.log", "a") as fdiag:    # 프레임별 신호 판정 진단
                    fdiag.write(f"{t:.2f} v={speed:.1f} {self.safety.state}\n")
        ok, mode = self._gate(t)
        if ok:
            st = self.safety.state if self.safety else ""
            if any(k in st for k in ("RED", "AEB", "SIDE", "follow")):   # 의도적 정지·추종 중 (검출이 끊겨도 3 s 유지)
                self.hold_until_t = t + 3.0
            why = self.monitor.check(t, speed, thr, hold=t < self.hold_until_t)
            if why is None and getattr(self, "_want_respawn", None):
                why = self._want_respawn
            self._want_respawn = None
            if why is not None:
                self._do_respawn(t, why)
                ok, mode = False, "respawn"
        else:
            self.monitor.reset(t)
        if not ok:
            steer, thr, brk = 0.0, 0.0, 1.0
        m = ActuationCommandStamped()
        m.header.stamp, m.header.frame_id = stamp, self.base_frame
        m.actuation.accel_cmd, m.actuation.brake_cmd = thr, brk
        m.actuation.steer_cmd = -steer          # CARLA steer(+우) → Autoware(+좌). interface 가 다시 부호 반전
        self.pub_act.publish(m)
        self._viz(stamp, out, tp)
        if self.n_frames % 10 == 1 and out.get("map"):
            self._map_diag(out["map"])
        if self.viewer is not None:
            hud = [(f"{mode}  v={speed * 3.6:4.1f} km/h  cmd={self.carla_drive.CMD_NAME[cmd]}  "
                    f"steer={steer:+.2f} thr={thr:.2f} brk={brk:.0f}  objs={n_obj}  respawn={self.n_respawn}  "
                    f"{self.safety.state if self.safety else ''}",
                    (255, 255, 255))]
            self.viewer.update(self._tf_now, self.route.preview(6), self._tgt_w, out, hud)
        self.n_frames += 1
        self.get_logger().info(
            f"{mode:8s} v={speed:4.1f} m/s v*={v_des:4.1f} cmd={self.carla_drive.CMD_NAME[cmd]:8s} "
            f"tgt=({tp[0]:+5.1f},{tp[1]:5.1f}) steer={steer:+.2f} thr={thr:.2f} brk={brk:.0f} obj={n_obj} "
            f"dt_sim={self._dt_sim:.2f}s lat={self._lat:.2f}s {self.safety.state if self.safety else ''}",
            throttle_duration_sec=2.0)

    def _map_diag(self, vecs):
        """예측 Center 벡터 점 ↔ CARLA 실제 차선 중심선 최근접 거리 (좌표 가설별 중앙값)."""
        from scipy.spatial import cKDTree
        if not hasattr(self, "_lane_tree"):
            pts = [w.transform.location for w in self.world.get_map().generate_waypoints(0.5)]
            self._lane_tree = cKDTree(np.array([[q.x, q.y] for q in pts]))
        P = np.concatenate([v for v, lb, _ in vecs if lb == 3] or [np.zeros((0, 2))])
        if len(P) < 5:
            return
        res = {}
        for name, Q in (("as-is", P), ("mirror-x", P * [-1, 1]), ("swap-xy", P[:, ::-1])):
            d, _ = self._lane_tree.query(self.carla_drive.lidar_to_world(self._tf_now, Q)[:, :2])
            res[name] = float(np.median(d))
        rnd = np.c_[np.random.uniform(-15, 15, len(P)), np.random.uniform(-30, 30, len(P))]
        res["random"] = float(np.median(self._lane_tree.query(self.carla_drive.lidar_to_world(self._tf_now, rnd)[:, :2])[0]))
        self.get_logger().info("map diag (median m to true lane center): " +
                               " ".join(f"{k}={v:.2f}" for k, v in res.items()) + f" n={len(P)}")

    def _lidar_to_base(self, xy):
        p = np.c_[xy, np.zeros(len(xy)), np.ones(len(xy))]
        e = (calib.LIDAR2EGO @ p.T).T
        return [Point(x=float(x + self.wheelbase / 2), y=float(y), z=0.3) for x, y in e[:, :2]]

    def _viz(self, stamp, out, tp):
        arr = MarkerArray()
        for i, (key, rgb, typ) in enumerate((("plan_spat", (0.1, 0.9, 0.2), Marker.LINE_STRIP),
                                             ("plan_temp", (0.2, 0.5, 1.0), Marker.SPHERE_LIST),
                                             ("target", (1.0, 0.2, 0.2), Marker.SPHERE_LIST))):
            mk = Marker()
            mk.header.stamp, mk.header.frame_id = stamp, self.base_frame
            mk.ns, mk.id, mk.type, mk.action = "hipad_plan", i, typ, Marker.ADD
            mk.pose.orientation.w = 1.0
            mk.scale.x = mk.scale.y = mk.scale.z = 0.25 if typ == Marker.LINE_STRIP else 0.6
            if key == "target":
                mk.scale.x = mk.scale.y = mk.scale.z = 1.2
            mk.color.r, mk.color.g, mk.color.b = rgb
            mk.color.a = 1.0
            pts = np.asarray([tp]) if key == "target" else np.r_[[[0.0, 0.0]], out[key]]
            mk.points = self._lidar_to_base(pts)
            arr.markers.append(mk)
        self.pub_viz.publish(arr)

    # ---------------------------------------------------------------- rviz debug
    def _publish_debug(self, stamp, imgs, out):
        """HiP-AD 3D 박스·벡터맵·계획을 카메라 영상에 투영해 발행 (구독자가 있을 때만).
        ~/debug/image: 전방 카메라(박스+벡터맵+계획), ~/debug/image_6cam: 6대 모자이크(박스, 전방은 맵·계획 포함),
        ~/debug/map: 벡터맵 3D 마커."""
        if self.pub_dbg_map.get_subscription_count():
            self.pub_dbg_map.publish(self._map_markers(stamp, out.get("map", [])))
        frame = self.cam_info[calib.CAMERA[0]].header.frame_id if calib.CAMERA[0] in self.cam_info else "camera"
        if self.pub_dbg_img.get_subscription_count():
            im = self._draw(imgs[calib.CAMERA[0]], calib.CAMERA[0], out, full=True)
            if self.debug_scale != 1.0:
                im = cv2.resize(im, None, fx=self.debug_scale, fy=self.debug_scale, interpolation=cv2.INTER_AREA)
            self.pub_dbg_img.publish(self._to_msg(stamp, frame, im))
        if self.pub_dbg_6.get_subscription_count():
            rows = []
            for row in (("CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT"),
                        ("CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT")):
                tiles = []
                for cam in row:
                    t_ = self._draw(imgs[cam], cam, out, full=(cam == "CAM_FRONT"), lw=4)
                    t_ = cv2.resize(t_, (480, 270), interpolation=cv2.INTER_AREA)
                    cv2.putText(t_, cam[4:], (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
                    cv2.putText(t_, cam[4:], (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
                    tiles.append(t_)
                rows.append(np.hstack(tiles))
            self.pub_dbg_6.publish(self._to_msg(stamp, frame, np.vstack(rows)))

    def _draw(self, img, cam, out, full=True, lw=2):
        """한 카메라 영상에 HiP-AD 박스(와 full 이면 벡터맵·계획)를 그린 사본."""
        P = self.calib["lidar2img"][cam]
        im = img.copy()
        H, W = im.shape[:2]

        def proj(pts3):
            c = (P @ np.c_[pts3, np.ones(len(pts3))].T).T
            ok = c[:, 2] > 0.5
            return (c[:, :2] / np.maximum(c[:, 2:3], 1e-3)).astype(np.int32), ok

        def poly(pts3, col, th):
            uv, ok = proj(pts3)
            for i in range(len(uv) - 1):
                if ok[i] and ok[i + 1]:
                    cv2.line(im, tuple(map(int, uv[i])), tuple(map(int, uv[i + 1])), col, th, cv2.LINE_AA)

        if full:
            gz = carla_drive.LIDAR_GROUND_Z
            for v, lb, _ in out.get("map", []):
                poly(np.c_[v, np.full(len(v), gz)], carla_drive.MAP_COLORS.get(lb, (200, 200, 200)), 2)
            if "plan_spat" in out:
                pl = np.r_[[[0.0, 0.0]], out["plan_spat"]]
                poly(np.c_[pl, np.full(len(pl), gz)], (60, 230, 60), 4)
        for b, name, s in zip(out["boxes"], out["names"], out["scores"]):
            col = BOX_COLORS.get(name, (0, 255, 255))
            uv, ok = proj(carla_drive.box_corners_lidar(b))
            if not ok.all():
                continue
            if uv[:, 0].max() < 0 or uv[:, 0].min() > W or uv[:, 1].max() < 0 or uv[:, 1].min() > H:
                continue                                  # 이 카메라 시야 밖
            for i, j in BOX_EDGES:
                cv2.line(im, tuple(map(int, uv[i])), tuple(map(int, uv[j])), col, lw, cv2.LINE_AA)
            x0, y0 = int(uv[4:, 0].min()), int(uv[4:, 1].min()) - 6
            cv2.putText(im, f"{name} {s:.2f}", (x0, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.7 * lw / 2, (0, 0, 0), 2 * lw, cv2.LINE_AA)
            cv2.putText(im, f"{name} {s:.2f}", (x0, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.7 * lw / 2, col, lw, cv2.LINE_AA)
        return im

    @staticmethod
    def _to_msg(stamp, frame, im):
        m = Image()
        m.header.stamp, m.header.frame_id = stamp, frame
        m.height, m.width, m.encoding, m.step = im.shape[0], im.shape[1], "bgr8", im.shape[1] * 3
        m.data = np.ascontiguousarray(im).tobytes()
        return m

    def _map_markers(self, stamp, vecs):
        arr = MarkerArray()
        clr = Marker()
        clr.header.stamp, clr.header.frame_id, clr.action = stamp, self.base_frame, Marker.DELETEALL
        arr.markers.append(clr)
        for i, (v, lb, _) in enumerate(vecs):
            if len(v) < 2:
                continue
            mk = Marker()
            mk.header.stamp, mk.header.frame_id = stamp, self.base_frame
            mk.ns, mk.id, mk.type, mk.action = carla_drive.MAP_NAMES[lb], i, Marker.LINE_STRIP, Marker.ADD
            mk.pose.orientation.w = 1.0
            mk.scale.x = 0.3 if lb == 3 else 0.15
            b, g, r = carla_drive.MAP_COLORS.get(lb, (200, 200, 200))
            mk.color.r, mk.color.g, mk.color.b, mk.color.a = r / 255, g / 255, b / 255, 0.9
            mk.points = self._lidar_to_base(v)
            arr.markers.append(mk)
        return arr

    # ---------------------------------------------------------------- outputs
    @staticmethod
    def _fill(kin_pose, kin_twist, shape, o):
        kin_pose.position.x, kin_pose.position.y, kin_pose.position.z = float(o["x"]), float(o["y"]), float(o["z"])
        kin_pose.orientation.z, kin_pose.orientation.w = math.sin(o["yaw"] / 2), math.cos(o["yaw"] / 2)
        # Autoware 규약: twist 는 객체 body 좌표 (linear.x = 진행방향 속도)
        c, s = math.cos(o["yaw"]), math.sin(o["yaw"])
        kin_twist.linear.x = float(c * o["vx"] + s * o["vy"])
        kin_twist.linear.y = float(-s * o["vx"] + c * o["vy"])
        shape.type = Shape.BOUNDING_BOX
        shape.dimensions.x, shape.dimensions.y, shape.dimensions.z = \
            float(o["length"]), float(o["width"]), float(o["height"])

    @staticmethod
    def _cls(label, score):
        oc = ObjectClassification()
        oc.label = getattr(ObjectClassification, aw_convert.CLASS_MAP[int(label)])
        oc.probability = float(score)
        return [oc]

    def _publish(self, stamp, objs, out, base_xy, base_yaw):
        det = DetectedObjects()
        det.header.stamp, det.header.frame_id = stamp, self.base_frame
        for o, s, lb in zip(objs, out["scores"], out["labels"]):
            d = DetectedObject()
            d.existence_probability = float(s)
            d.classification = self._cls(lb, s)
            k = d.kinematics
            k.orientation_availability = DetectedObjectKinematics.AVAILABLE  # 모델이 방향(부호 포함) 회귀
            k.has_twist = True
            self._fill(k.pose_with_covariance.pose, k.twist_with_covariance.twist, d.shape, o)
            det.objects.append(d)
        self.pub_det.publish(det)

        pred = PredictedObjects()
        pred.header.stamp, pred.header.frame_id = stamp, "map"
        for o, s, lb in zip(aw_convert.base_to_map(objs, base_xy, base_yaw), out["scores"], out["labels"]):
            po = PredictedObject()
            po.object_id.uuid = list(uuid.uuid4().bytes)
            po.existence_probability = float(s)
            po.classification = self._cls(lb, s)
            k = po.kinematics
            self._fill(k.initial_pose_with_covariance.pose, k.initial_twist_with_covariance.twist, po.shape, o)
            pred.objects.append(po)
        self.pub_pred.publish(pred)


def main():
    import signal
    rclpy.init(signal_handler_options=rclpy.signals.SignalHandlerOptions.NO)
    node = HipadNode()

    def _exit(*_):
        # 빠른 종료: CARLA 센서는 listen 만 멈추고(destroy 는 서버 정지 위험) 즉시 프로세스 종료
        try:
            if getattr(node, "viewer", None) is not None:
                node.viewer.running = False
                node.viewer.cam.stop()
            if getattr(node, "monitor", None) is not None:
                node.monitor.sensor.stop()
        finally:
            os._exit(0)
    signal.signal(signal.SIGINT, _exit)
    signal.signal(signal.SIGTERM, _exit)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        # 주의: sync mode 중 부착 센서 destroy 가 CARLA 서버 정지를 유발한 적이 있어 listen 만 멈춘다.
        #       남은 센서는 다음 run_autoware.sh 실행 시 interface 의 load_world 로 정리된다.
        if getattr(node, "viewer", None) is not None:
            node.viewer.running = False
            node.viewer.cam.stop()
        if getattr(node, "monitor", None) is not None:
            node.monitor.sensor.stop()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
