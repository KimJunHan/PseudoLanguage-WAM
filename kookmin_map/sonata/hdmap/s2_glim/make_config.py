"""GLIM 설정 디렉터리 생성: 기본 config(이미지에서 복사한 config/) 를 소나타 센서에 맞게 고쳐 config_sonata/ 로 쓴다.
  sonata/slam/.venv/bin/python make_config.py            (컨테이너에서)
- T_lidar_imu = inv(T_ins_lidar(장착 보정, INS_DX)) ; INS body(NED 식: x 앞, y 오른쪽, z 아래) 가 IMU 프레임
- 토픽 /velodyne_points, /imu ; 확장 모듈 libgnss_global.so (/gnss, PoseWithCovarianceStamped 5186 축약 좌표)
- 뷰어 모듈 제외(헤드리스)"""
import os, re, json, sys, numpy as np
from scipy.spatial.transform import Rotation as Rot
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "..", "..", "slam"))
from ins_map import load_calib
INS_DX = float(os.environ.get("SONATA_INS_DX", 1.0))
T_il = load_calib(); T_il[0, 3] -= INS_DX                 # INS ← lidar
T_li = np.linalg.inv(T_il)                                # lidar ← INS(IMU)
q = Rot.from_matrix(T_li[:3, :3]).as_quat()               # x y z w
src, dst = os.path.join(here, "config"), os.path.join(here, "config_sonata"); os.makedirs(dst, exist_ok=True)
def edit(name, subs):
    s = open(os.path.join(src, name)).read()
    for pat, rep in subs:
        s2 = re.sub(pat, rep, s, count=1, flags=re.S)
        assert s2 != s, (name, pat); s = s2
    open(os.path.join(dst, name), "w").write(s)
for f in os.listdir(src):
    if f.endswith(".json"): open(os.path.join(dst, f), "w").write(open(os.path.join(src, f)).read())
tli = ",\n      ".join(f"{v:.6f}" for v in [*T_li[:3, 3], *q])
edit("config_sensors.json", [
    (r'"T_lidar_imu": \[.*?\]', f'"T_lidar_imu": [\n      {tli}\n    ]'),
    (r'"ring_field": ""', '"ring_field": "ring"'),
])
edit("config_ros.json", [
    (r'"extension_modules": \[.*?\]', '"extension_modules": [\n      "libmemory_monitor.so",\n      "libgnss_global.so"\n    ]'),
    (r'"imu_topic": "[^"]*"', '"imu_topic": "/imu"'),
    (r'"points_topic": "[^"]*"', '"points_topic": "/velodyne_points"'),
])
edit("config_preprocess.json", [
    (r'"distance_near_thresh": [0-9.]+', '"distance_near_thresh": 2.5'),     # 차체·루프랙 제외 (ins_map rmin)
    (r'"distance_far_thresh": [0-9.]+', '"distance_far_thresh": 80.0'),
    (r'"random_downsample_target": \d+', '"random_downsample_target": 15000'),
])
# 전체 bag(32 분, ~600 submap) 에서 GPU 12 GB 가 모자라 cudaErrorMemoryAllocation → submap 점·voxelmap 축소
edit("config_sub_mapping_gpu.json", [(r'"submap_target_num_points": \d+', '"submap_target_num_points": 20000')])
edit("config_global_mapping_gpu.json", [(r'"randomsampling_rate": [0-9.]+', '"randomsampling_rate": 0.5'), (r'"submap_voxel_resolution": [0-9.]+', '"submap_voxel_resolution": 1.0'),
    (r'"submap_voxel_resolution_max": [0-9.]+', '"submap_voxel_resolution_max": 2.0'), (r'"max_implicit_loop_distance": [0-9.]+', '"max_implicit_loop_distance": 60.0')])
edit("config.json", [(r'"config_global_mapping": "config_global_mapping_gpu.json"', '"config_global_mapping": "config_global_mapping_gpu.json",\n    "config_gnss_global": "config_gnss_global.json"')])
json.dump({"gnss": {"gnss_topic": "/gnss", "min_baseline": 30.0, "prior_inf_scale": [1e9, 1e9, 1e8]}}, open(os.path.join(dst, "config_gnss_global.json"), "w"), indent=2)
print("T_lidar_imu t =", np.round(T_li[:3, 3], 4), "q(xyzw) =", np.round(q, 5), "\n euler(lidar<-imu, ZYX deg) =", np.round(Rot.from_matrix(T_li[:3, :3]).as_euler("ZYX", degrees=True), 2))
