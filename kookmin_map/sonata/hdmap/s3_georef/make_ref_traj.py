"""3단계 기준 궤적: RTK-INS(PVA) → 라이다 원점 pose, EPSG:5186(축약: x-199000, y-556000) TUM 파일.
  sonata/slam/.venv/bin/python make_ref_traj.py sonata/slam/data OUT_DIR
출력: ref_rtk_fixed.tum (라이다 원점, pos_status==4 만), ref_rtk_fixed_ins.tum (INS 원점; GLIM traj_imu 비교용), ref_all.tum (전체), ref_meta.json"""
import sys, glob, os, json, yaml, numpy as np
from pyproj import Transformer
from scipy.spatial.transform import Rotation as Rot
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "slam"))
from ins_map import load_calib, X_OFF, Y_OFF, R_ENU_NED   # 장착 보정(pitch/roll -1°) 포함 T_ins_lidar
INS_DX = float(os.environ.get("SONATA_INS_DX", 1.0))     # sweep 결과: INS 기준점이 캘리브레이션보다 1.0 m 앞
d, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
nav = np.concatenate([np.load(f)["nav"] for f in sorted(glob.glob(f"{d}/parts/*.npz"), key=lambda p: int(p.rsplit("_", 1)[1].split(".")[0]))])
nav = nav[np.argsort(nav[:, 1])]
t = nav[:, 1] + 315964800 - 18                            # GPS → unix (bag 기록기 시계와 5 ms 이내 일치)
tr = Transformer.from_crs("EPSG:4326", "EPSG:5186", always_xy=True)
x, y = tr.transform(nav[:, 3], nav[:, 2]); p_ins = np.c_[x - X_OFF, y - Y_OFF, nav[:, 4]]
R_eb = Rot.from_matrix(R_ENU_NED @ Rot.from_euler("ZYX", nav[:, [10, 9, 8]], degrees=True).as_matrix())   # ENU ← INS body
T = load_calib(); T[0, 3] -= INS_DX                       # ins_map.build_map 과 동일
t_lidar_in_ins = T[:3, 3]                                 # 라이다 원점의 INS body 좌표 (T_ins_lidar 의 평행이동)
p_lidar = p_ins + R_eb.apply(np.tile(t_lidar_in_ins, (len(nav), 1)))
R_el = R_eb * Rot.from_matrix(T[:3, :3])                  # ENU ← lidar = (ENU ← ins)(ins ← lidar)
q = R_el.as_quat()
fixed = nav[:, 12] == 4
def write(path, m, step):
    idx = np.nonzero(m)[0][::step]
    np.savetxt(path, np.c_[t[idx], p_lidar[idx], q[idx]], fmt="%.6f %.4f %.4f %.4f %.7f %.7f %.7f %.7f")
    return len(idx)
n1 = write(f"{out}/ref_rtk_fixed.tum", fixed, 10); n2 = write(f"{out}/ref_all.tum", np.ones(len(nav), bool), 10)
q_ins = R_eb.as_quat(); idx = np.nonzero(fixed)[0][::10]       # INS(IMU) 원점 기준 (GLIM traj_imu.txt 비교용)
np.savetxt(f"{out}/ref_rtk_fixed_ins.tum", np.c_[t[idx], p_ins[idx], q_ins[idx]], fmt="%.6f %.4f %.4f %.4f %.7f %.7f %.7f %.7f")
json.dump(dict(crs="EPSG:5186", x_off=X_OFF, y_off=Y_OFF, frame="lidar origin, ENU/5186 axes", t="unix", ins_dx=INS_DX,
               n_fixed=int(n1), n_all=int(n2), t0=float(t[0]), t1=float(t[-1]), rtk_fixed_ratio=float(fixed.mean())), open(f"{out}/ref_meta.json", "w"), indent=1)
print(f"nav {len(nav)} samples {t[-1]-t[0]:.0f} s, RTK fixed {fixed.mean()*100:.1f}% → {n1} / all {n2} poses (10 Hz); xy range {p_lidar[:,0].min():.0f}..{p_lidar[:,0].max():.0f}, {p_lidar[:,1].min():.0f}..{p_lidar[:,1].max():.0f}")
