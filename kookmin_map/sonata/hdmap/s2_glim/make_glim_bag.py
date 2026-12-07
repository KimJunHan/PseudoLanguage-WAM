"""소나타 bag(mcap, arntek 커스텀 메시지) → GLIM 입력 bag(mcap): /velodyne_points 그대로 복사 + /imu(sensor_msgs/Imu)
+ /gnss(geometry_msgs/PoseWithCovarianceStamped; glim_ext libgnss_global 입력. INS-PVA 위치 = **INS(IMU) 원점**의
EPSG:5186 축약 좌표(x-199000, y-556000), RTK fixed(pos_status 4) 만, 5 Hz).
  gnss_global 모듈은 IMU 프레임 submap 원점에 translation prior 를 걸고 IMU-GNSS 변환을 무시하므로 IMU 원점 좌표를 줘야 한다
  (라이다 원점을 줬을 때 |t_lidar_imu|=0.94 m 의 일정한 잔차가 남았음). 안테나 좌표(GNSSB)는 레버암이 heading 에 따라 돌아 부적합.
IMU 시각은 GPS 시각(week/sec/nano)을 쓰되 기록기 시계(라이다 stamp 기준)로 평행이동.
  sonata/slam/.venv/bin/python make_glim_bag.py BAG_DIR OUT.mcap [--limit N]   (컨테이너에서; 2단계 GLIM)"""
import sys, glob, os, struct, numpy as np
from mcap.reader import make_reader
from mcap.writer import Writer as McapWriter, CompressionType
from mcap_ros2.decoder import DecoderFactory
from mcap_ros2.writer import Writer as RosWriter
from pyproj import Transformer
from scipy.spatial.transform import Rotation as Rot
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "slam"))
from ins_map import load_calib, X_OFF, Y_OFF, R_ENU_NED
INS_DX = float(os.environ.get("SONATA_INS_DX", 1.0))
T_IL = load_calib(); T_IL[0, 3] -= INS_DX                 # INS body ← lidar (make_ref_traj.py 와 동일)
T_LID_IN_INS = -T_IL[:3, :3].T @ T_IL[:3, 3]              # 라이다 원점의 INS body 좌표
TR5186 = Transformer.from_crs("EPSG:4326", "EPSG:5186", always_xy=True)

GPS_EPOCH, LEAP = 315964800.0, 18.0
SHARE = "/opt/ros/humble/share"
def msgdef(pkg, name, deps):
    """ros2msg 스키마 텍스트: 본문 + 의존 메시지 정의."""
    txt = open(f"{SHARE}/{pkg}/msg/{name}.msg").read()
    for dp, dn in deps:
        txt += "\n================================================================================\nMSG: %s/msg/%s\n%s" % (dp, dn, open(f"{SHARE}/{dp}/msg/{dn}.msg").read())
    return txt

bag, out = sys.argv[1], sys.argv[2]
limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else 10**9
files = sorted(glob.glob(f"{bag}/*.mcap"), key=lambda p: int(p.rsplit("_", 1)[1].split(".")[0]))[:limit]
rw = RosWriter(open(out, "wb"), compression=CompressionType.ZSTD)
raw = rw._writer                      # 같은 파일에 라이다 메시지를 CDR 그대로 쓰기 위한 저수준 writer
imu_schema = rw.register_msgdef("sensor_msgs/msg/Imu", msgdef("sensor_msgs", "Imu", [("std_msgs", "Header"), ("builtin_interfaces", "Time"), ("geometry_msgs", "Quaternion"), ("geometry_msgs", "Vector3")]))
fix_schema = rw.register_msgdef("geometry_msgs/msg/PoseWithCovarianceStamped", msgdef("geometry_msgs", "PoseWithCovarianceStamped", [("std_msgs", "Header"), ("builtin_interfaces", "Time"), ("geometry_msgs", "PoseWithCovariance"), ("geometry_msgs", "Pose"), ("geometry_msgs", "Point"), ("geometry_msgs", "Quaternion")]))
lidar_ch = None; n = {"lidar": 0, "imu": 0, "gnss": 0, "pva": 0}; dts = []; gps_minus_hdr = []
def gps_unix(m): return GPS_EPOCH + m.week.data * 604800 + m.sec.data + m.nano_sec.data * 1e-9 - LEAP
def hdr_t(m): return m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
# 1) 기록기 시계 - GPS 시계 차이 (첫 파일 IMU 로 추정)
with open(files[0], "rb") as fh:
    for sch, ch, msg, m in make_reader(fh, decoder_factories=[DecoderFactory()]).iter_decoded_messages(topics=["/ARN_RAW_IMU"]):
        gps_minus_hdr.append(gps_unix(m) - hdr_t(m))
        if len(gps_minus_hdr) > 3000: break
shift = -float(np.median(gps_minus_hdr))      # t_rec ≈ t_gps + shift
print(f"IMU: GPS시각 - header stamp: median {np.median(gps_minus_hdr):+.4f} s (p5 {np.percentile(gps_minus_hdr,5):+.4f} p95 {np.percentile(gps_minus_hdr,95):+.4f}) → IMU/GNSS stamp = GPS + ({shift:+.4f})", flush=True)
def stamp(t): s = int(t); return {"sec": s, "nanosec": int(round((t - s) * 1e9))}
last_imu = None
for f in files:
    with open(f, "rb") as fh:
        r = make_reader(fh, decoder_factories=[DecoderFactory()])
        for sch, ch, msg, m in r.iter_decoded_messages(topics=["/velodyne_points", "/ARN_RAW_IMU", "/ARN_NAV_PVA"]):
            if ch.topic == "/velodyne_points":
                if lidar_ch is None:
                    sid = raw.register_schema(sch.name, sch.encoding, sch.data); lidar_ch = raw.register_channel("/velodyne_points", ch.message_encoding, sid)
                raw.add_message(lidar_ch, msg.log_time, msg.data, msg.publish_time); n["lidar"] += 1
            elif ch.topic == "/ARN_RAW_IMU":
                t = gps_unix(m) + shift
                if last_imu is not None: dts.append(t - last_imu)
                last_imu = t
                rw.write_message("/imu", imu_schema, {"header": {"stamp": stamp(t), "frame_id": "ins"},
                    "orientation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0}, "orientation_covariance": [-1.0] + [0.0] * 8,
                    "angular_velocity": {"x": float(m.gyro_x.data), "y": float(m.gyro_y.data), "z": float(m.gyro_z.data)}, "angular_velocity_covariance": [0.0] * 9,
                    "linear_acceleration": {"x": float(m.acc_x.data), "y": float(m.acc_y.data), "z": float(m.acc_z.data)}, "linear_acceleration_covariance": [0.0] * 9},
                    log_time=int(t * 1e9), publish_time=int(t * 1e9)); n["imu"] += 1
            else:
                n["pva"] += 1
                if n["pva"] % 20 or int(m.pos_status.data) != 4: continue          # 5 Hz, RTK fixed 만
                t = gps_unix(m) + shift
                x, y = TR5186.transform(m.lon.data, m.lat.data)
                p = np.array([x - X_OFF, y - Y_OFF, m.height.data])        # INS 원점 (PVA 는 INS 기준점 위치)
                cov = [0.0] * 36; cov[0] = cov[7] = 0.02 ** 2; cov[14] = 0.05 ** 2
                rw.write_message("/gnss", fix_schema, {"header": {"stamp": stamp(t), "frame_id": "epsg5186_shifted_ins"},
                    "pose": {"pose": {"position": {"x": float(p[0]), "y": float(p[1]), "z": float(p[2])}, "orientation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0}}, "covariance": cov}},
                    log_time=int(t * 1e9), publish_time=int(t * 1e9)); n["gnss"] += 1
    print(f"  {os.path.basename(f)}: lidar {n['lidar']} imu {n['imu']} gnss {n['gnss']}", flush=True)
rw.finish()
d = np.array(dts); print(f"done {out}: {n}  IMU dt median {np.median(d)*1e3:.2f} ms, max {d.max()*1e3:.1f} ms, dt<0: {(d<0).sum()}, size {os.path.getsize(out)/1e9:.2f} GB")
