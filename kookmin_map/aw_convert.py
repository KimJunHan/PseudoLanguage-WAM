"""HiP-AD(B2D lidar 좌표) ↔ Autoware(base_link) 변환. ROS 의존성 없음 (단위 테스트 가능).

프레임 관계
- Autoware base_link : 후륜축 중심, 지면. x 전방, y 좌측, z 상방
- B2D ego            : 차량 중심 = base_link + (wheelbase/2, 0, 0)
  (autoware_carla_interface coordinate_transformer.base_link_to_vehicle_center 와 동일 가정)
- B2D lidar          : calib.LIDAR2EGO (x 우측, y 전방)

HiP-AD 박스: [x, y, z, l, w, h, yaw, vx, vy, (vz)] lidar 좌표, yaw = heading_lidar.
  (converter 는 [w,l,h, -heading-π/2] 로 저장하지만 Bench2DriveDataset 의 remap_box(기본 True)가
   학습 시 [l,w,h, heading] 으로 바꾼다 → 모델 출력도 이 규약. CARLA 실측으로 확인: problem2_probe)
  → heading_base = heading_lidar - π/2 = yaw - π/2
"""
import math

import numpy as np

import calib

DEFAULT_WHEELBASE = 2.85   # autoware_carla_interface 기본값 (Lincoln MKZ 와 동일)

# HiP-AD DET_CLASSES → Autoware ObjectClassification 이름 (autoware_tensorrt_vad carla_tiny remapper 와 동일)
CLASS_MAP = ["CAR", "CAR", "TRUCK", "BICYCLE", "UNKNOWN", "UNKNOWN", "UNKNOWN", "PEDESTRIAN", "UNKNOWN"]


def lidar2base(wheelbase=DEFAULT_WHEELBASE):
    T = np.eye(4)
    T[0, 3] = wheelbase / 2.0
    return T @ calib.LIDAR2EGO


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def boxes_to_base(boxes, wheelbase=DEFAULT_WHEELBASE):
    """HiP-AD boxes(lidar) → base_link 기준 dict 리스트(center, yaw, length/width/height, vx/vy)."""
    L2B = lidar2base(wheelbase)
    R2 = L2B[:2, :2]
    out = []
    for b in np.atleast_2d(boxes):
        c = L2B @ np.r_[b[:3], 1.0]
        v = R2 @ b[7:9] if len(b) >= 9 else np.zeros(2)
        out.append(dict(x=c[0], y=c[1], z=c[2], yaw=wrap(b[6] - math.pi / 2),
                        length=b[3], width=b[4], height=b[5], vx=v[0], vy=v[1]))
    return out


def base_to_map(objs, base_xy, base_yaw):
    """base_link 기준 객체 → map 기준 (odom 포즈 사용, 평면 2D 변환)."""
    c, s = math.cos(base_yaw), math.sin(base_yaw)
    res = []
    for o in objs:
        m = dict(o)
        m["x"] = base_xy[0] + c * o["x"] - s * o["y"]
        m["y"] = base_xy[1] + s * o["x"] + c * o["y"]
        m["yaw"] = wrap(o["yaw"] + base_yaw)
        m["vx"], m["vy"] = c * o["vx"] - s * o["vy"], s * o["vx"] + c * o["vy"]
        res.append(m)
    return res


def ego_pose_from_base(base_xy, base_yaw, wheelbase=DEFAULT_WHEELBASE):
    """odom(base_link) 포즈 → HiP-AD ego(차량 중심) 포즈 (xy, theta). temporal 정렬용."""
    d = wheelbase / 2.0
    return (base_xy[0] + d * math.cos(base_yaw), base_xy[1] + d * math.sin(base_yaw)), base_yaw


def calib_from_tf(T_cam_from_base, K, wheelbase=DEFAULT_WHEELBASE, scale=(1.0, 1.0)):
    """조건 B: TF(base_link→camera_optical) + camera_info K 로 HiP-AD calib 생성.
    T_cam_from_base: {cam: 4x4 (p_cam = T @ p_base)}, K: {cam: 3x3}. scale: 이미지 리사이즈 배율(sx, sy)."""
    L2B = lidar2base(wheelbase)
    out = {"lidar2cam": {}, "cam2img": {}, "lidar2img": {}}
    for name in calib.CAMERA:
        l2c = T_cam_from_base[name] @ L2B
        K4 = np.eye(4)
        K4[:3, :3] = K[name]
        K4[0, :] *= scale[0]
        K4[1, :] *= scale[1]
        out["lidar2cam"][name] = l2c
        out["cam2img"][name] = K4
        out["lidar2img"][name] = K4 @ l2c
    return out


MIRROR_Y = np.diag([1.0, -1.0, 1.0, 1.0])


def mirror_link_pose(T_base_link):
    """base_link 기준 camera_link 자세를 xz 평면에 대해 반사 (y→−y, yaw→−yaw, roll→−roll).
    autoware carla_sensor_kit 은 sensor_kit_calibration.yaml 을 CARLA 좌표(y=오른쪽)로 적어
    CARLA 센서는 올바르게 스폰되지만 ROS TF(y=왼쪽)에서는 좌/우 측면 카메라가 뒤바뀐다. 그 TF 를 바로잡는다.
    M·T·M 은 det=+1 이라 올바른 강체변환으로 남는다."""
    return MIRROR_Y @ T_base_link @ MIRROR_Y


def tf_to_matrix(t, q):
    """translation(x,y,z) + quaternion(x,y,z,w) → 4x4."""
    x, y, z, w = q
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T
