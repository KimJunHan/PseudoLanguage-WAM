#!/usr/bin/env python3
"""CARLA ego 센서 구성을 실차(소나타 DN8, sonata/sonata_6cam_calib.yaml)와 같게 만든다.
  1) carla_sensor_kit_description 사본(오버레이 prefix)에 소나타 위치의 sensor_kit_calibration.yaml
     → autoware_carla_interface 가 이 위치에 CARLA 센서를 붙이고, Autoware TF(URDF)도 같은 값을 씀
  2) config/sensor_mapping_sonata.yaml: 카메라 6대 1280×720·fov=2·atan(640/fx), VLP-32C(32ch, +15~−25°, 200 m, 10 Hz, ~600k pts/s)
카메라 이름은 HiP-AD 입력 순서에 맞춰 CAM_* 로 둠: cam0=FRONT, cam1=FRONT_RIGHT, cam5=FRONT_LEFT, cam3=BACK, cam2=BACK_RIGHT, cam4=BACK_LEFT
(소나타 calib 은 LiDAR 좌표: x 앞 y 왼쪽 z 위, yaw +왼쪽. carla kit yaml 은 원본과 같은 CARLA 관례(y 오른쪽, yaw +오른쪽)로 씀 → hipad_node tf_mirror_y 그대로)
LiDAR 의 차체 앞뒤 위치는 calib 에 없어 센서 배치도(sonata/sonata sensor position.png)에서 추정: 차 중심 0.14 m 뒤 → base_link(뒤축) +1.285 m.
높이는 calib 의 lidar_height_above_ground_m 1.70. 렌즈 왜곡(k1≈−0.28)은 넣지 않음(CARLA 렌즈 모델이 달라 HiP-AD 입력은 왜곡 보정된 영상으로 가정).
  python3 scripts/make_sonata_sensor_kit.py [/tmp/aw_kit_sonata]   → 출력 prefix 경로 출력"""
import math, os, shutil, sys, yaml
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/aw_kit_sonata"
SRC = "/opt/autoware/share/carla_sensor_kit_description"
C = yaml.safe_load(open(os.path.join(ROOT, "sonata/sonata_6cam_calib.yaml")))
LIDAR_X, LIDAR_Z = 1.285, float(C["ins"]["lidar_height_above_ground_m"])
NAME = {"cam0": "CAM_FRONT", "cam1": "CAM_FRONT_RIGHT", "cam5": "CAM_FRONT_LEFT", "cam3": "CAM_BACK", "cam2": "CAM_BACK_RIGHT", "cam4": "CAM_BACK_LEFT"}
def pose(p, ypr=(0, 0, 0)):   # 소나타 LiDAR 좌표의 점·시선(도) → carla kit yaml (base_link, y 오른쪽)
    y_, p_, r_ = ypr
    return dict(x=round(LIDAR_X + p[0], 4), y=round(-p[1], 4), z=round(LIDAR_Z + p[2], 4),
                roll=round(-math.radians(r_), 6), pitch=round(math.radians(p_), 6), yaw=round(-math.radians(y_), 6))
kit = {}
for cam, nm in NAME.items():
    c = C["cameras"][cam]; v = c["viewing_direction_deg"]
    kit[f"{nm}/camera_link"] = pose(c["camera_position_in_lidar"], (v["yaw"], v["pitch"], v["roll"]))
kit["velodyne_top_base_link"] = pose([0, 0, 0])
ins = C["ins"]["ins_position_in_lidar"]; ant = C["gnss_antenna"]["antenna_position_in_lidar"]
kit["gnss_link"] = dict(pose(ant), z=0.0)          # z=0: interface 의 GNSS/IMU 높이 가정 유지(원본 kit 주석), x·y 만 실차 위치
kit["tamagawa/imu_link"] = dict(pose(ins), z=0.0)
# 1) 오버레이 패키지
dst = os.path.join(OUT, "share/carla_sensor_kit_description")
if os.path.exists(OUT): shutil.rmtree(OUT)
shutil.copytree(SRC, dst)
os.makedirs(os.path.join(OUT, "share/ament_index/resource_index/packages"), exist_ok=True)
open(os.path.join(OUT, "share/ament_index/resource_index/packages/carla_sensor_kit_description"), "w").close()
with open(os.path.join(dst, "config/sensor_kit_calibration.yaml"), "w") as f:
    f.write("# 소나타 DN8 실차 센서 배치 (scripts/make_sonata_sensor_kit.py 가 sonata/sonata_6cam_calib.yaml 에서 생성)\n"
            "# base_link = 뒤축 중심 지면, CARLA 관례 y 오른쪽 (원본 carla_sensor_kit 과 같음)\n")
    yaml.safe_dump({"sensor_kit_base_link": kit}, f, sort_keys=False)
# 2) sensor mapping
M = yaml.safe_load(open(os.path.join(ROOT, "config/sensor_mapping_dense.yaml")))
for cam, nm in NAME.items():
    c = C["cameras"][cam]; e = M["sensor_mappings"][f"{nm}/camera_link"]
    e["parameters"].update(image_size_x=int(c["image_width"]), image_size_y=int(c["image_height"]),
                           fov=round(math.degrees(2 * math.atan(c["image_width"] / 2 / c["fx"])), 2))
    e["ros_config"]["frequency_hz"] = 20                 # 실차 트리거 카메라 20 Hz (sensor.txt)
L = M["sensor_mappings"]["velodyne_top_base_link"]
L["parameters"].update(range=200, channels=32, points_per_second=600000, upper_fov=15.0, lower_fov=-25.0, rotation_frequency=10)
L["ros_config"]["frequency_hz"] = 10
fo = os.path.join(ROOT, "config/sensor_mapping_sonata.yaml")
with open(fo, "w") as f:
    f.write("# 소나타 DN8 실차 센서 (scripts/make_sonata_sensor_kit.py 생성): 카메라 6대 1280x720 (STURDeCam25), VLP-32C, GNSS/IMU\n")
    yaml.safe_dump(M, f, sort_keys=False, allow_unicode=True)
for k, v in kit.items(): print(f"{k:28s} x {v['x']:6.3f} y {v['y']:6.3f} z {v['z']:5.2f} yaw {math.degrees(v['yaw']):7.1f}")
print({nm: M["sensor_mappings"][f"{nm}/camera_link"]["parameters"]["fov"] for nm in NAME.values()})
print(OUT)
