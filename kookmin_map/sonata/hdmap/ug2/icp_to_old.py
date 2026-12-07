"""새 bag(지하 1·2층) georef 지도를 기존 georef 지도(첫 bag: 지상+경사로+지하 3층)에 ICP 로 맞춤.
겹치는 곳 = 지상 입구 주변 + 진입 경사로. 새 지도 범위 안의 기존 점만 쓰고, 0.2 m 다운샘플, point-to-plane, 거리 2→0.5 m 단계.
결과 T(4x4, 새 5186 → 기존 5186) 저장 + 새 traj·las 에 적용한 *_icp 파일
  python icp_to_old.py NEW_DIR OLD_DIR"""
import sys, json, numpy as np, laspy, open3d as o3d
N, O = sys.argv[1].rstrip("/") + "/", sys.argv[2].rstrip("/") + "/"
def load(p, step):
    l = laspy.read(p); X = np.c_[l.x, l.y, l.z][::step]; return l, X
ln, Xn = load(N + "map_5186.las", 3)
X_OFF, Y_OFF = 199000.0, 556000.0
lo = laspy.read(O + "map_5186.las"); Xo = np.c_[lo.x, lo.y, lo.z]
b0, b1 = Xn.min(0) - 5, Xn.max(0) + 5
m = np.all((Xo >= b0) & (Xo <= b1), 1); Xo = Xo[m]; print("old pts in bbox", len(Xo), "new", len(Xn))
c = Xn.mean(0)
def pc(X):
    p = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(X - c)); p = p.voxel_down_sample(0.2)
    p.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.8, max_nn=30)); return p
pn, po = pc(Xn), pc(Xo)
T = np.eye(4)
for d in (2.0, 1.0, 0.5, 0.3):
    r = o3d.pipelines.registration.registration_icp(pn, po, d, T, o3d.pipelines.registration.TransformationEstimationPointToPlane(),
                                                    o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=60))
    T = r.transformation; print(f"d {d}: fitness {r.fitness:.3f} rmse {r.inlier_rmse:.3f}")
S = np.eye(4); S[:3, 3] = -c; Si = np.eye(4); Si[:3, 3] = c; TT = Si @ T @ S
yaw = np.degrees(np.arctan2(TT[1, 0], TT[0, 0])); print("보정: 이동", np.round(TT[:3, 3] + TT[:3, :3] @ np.zeros(3), 3), "yaw", round(yaw, 3), "°")
json.dump(dict(T=TT.tolist(), fitness=r.fitness, rmse=r.inlier_rmse), open(N + "T_icp_old.json", "w"), indent=1)
# 적용
l = laspy.read(N + "map_5186.las"); P = np.c_[l.x, l.y, l.z] @ TT[:3, :3].T + TT[:3, 3]
l.x, l.y, l.z = P[:, 0], P[:, 1], P[:, 2]; l.write(N + "map_5186_icp.las")
from scipy.spatial.transform import Rotation as Rot
Tr = np.loadtxt(N + "traj_5186.tum"); p = Tr[:, 1:4] @ TT[:3, :3].T + TT[:3, 3]
q = (Rot.from_matrix(TT[:3, :3]) * Rot.from_quat(Tr[:, 4:8])).as_quat()
np.savetxt(N + "traj_5186_icp.tum", np.c_[Tr[:, 0], p, q], fmt="%.9f")
print("saved", N + "map_5186_icp.las", N + "traj_5186_icp.tum")
