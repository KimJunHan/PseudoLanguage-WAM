"""3단계 georeference: GLIM 궤적 → RTK-INS 기준 궤적에 Umeyama(SE3, 스케일 없음) 정렬 → 변환 행렬 저장,
raw 스캔(sonata/slam/data/scans, x y z i t)을 GLIM 궤적으로 deskew·누적해 EPSG:5186(축약) LAS 로 출력.
  sonata/slam/.venv/bin/python georef.py DUMP_DIR REF.tum SCANS_DIR OUT_DIR [--every 2] [--voxel 0.05] [--t0 s --t1 s]
출력: T_5186_world.json (4x4, GLIM world → EPSG:5186 축약; x_off/y_off 포함), traj_5186.tum (라이다 원점),
      map_5186.las (x y z intensity, 좌표 = 5186 축약 double), align_stats.json (정렬 후 RMSE 등)"""
import sys, os, glob, json, argparse, numpy as np
from scipy.spatial.transform import Rotation as Rot, Slerp
from scipy.spatial import cKDTree
import laspy

X_OFF, Y_OFF = 199000.0, 556000.0
ap = argparse.ArgumentParser(); ap.add_argument("dump"); ap.add_argument("ref"); ap.add_argument("scans"); ap.add_argument("out")
ap.add_argument("--every", type=int, default=2); ap.add_argument("--voxel", type=float, default=0.05)
ap.add_argument("--rmin", type=float, default=2.5); ap.add_argument("--rmax", type=float, default=60.0)
ap.add_argument("--t0", type=float, default=None); ap.add_argument("--t1", type=float, default=None)
ap.add_argument("--yaw_only", action="store_true", help="4-DOF(x,y,z,yaw) 정렬: RTK 가 한곳에 몰린 bag(지하주차장)에서 roll/pitch 가 틀어지는 것 방지 (GLIM 은 IMU 로 이미 중력 정렬)")
ap.add_argument("--traj", default="traj_lidar.txt"); ap.add_argument("--max_dt", type=float, default=0.05)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)

est = np.loadtxt(os.path.join(a.dump, a.traj)); ref = np.loadtxt(a.ref)        # TUM: t x y z qx qy qz qw
# --- 1) 시각 매칭 → Umeyama SE3 (ref ← est)
j = np.searchsorted(ref[:, 0], est[:, 0]); j = np.clip(j, 1, len(ref) - 1)
j = np.where(np.abs(ref[j, 0] - est[:, 0]) < np.abs(ref[j - 1, 0] - est[:, 0]), j, j - 1)
ok = np.abs(ref[j, 0] - est[:, 0]) < a.max_dt
P, Q = est[ok, 1:4], ref[j[ok], 1:4]
def umeyama_se3(P, Q):
    mp, mq = P.mean(0), Q.mean(0); H = (P - mp).T @ (Q - mq) / len(P)
    U, S, Vt = np.linalg.svd(H); D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U) * np.linalg.det(Vt))
    R = Vt.T @ D @ U.T; return R, mq - R @ mp
def umeyama_yaw(P, Q):
    mp, mq = P.mean(0), Q.mean(0); A, B = P[:, :2] - mp[:2], Q[:, :2] - mq[:2]
    th = np.arctan2((A[:, 0] * B[:, 1] - A[:, 1] * B[:, 0]).sum(), (A * B).sum()); c, s_ = np.cos(th), np.sin(th)
    R = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1.0]]); return R, mq - R @ mp
R, t = (umeyama_yaw if a.yaw_only else umeyama_se3)(P, Q); T = np.eye(4); T[:3, :3], T[:3, 3] = R, t
res = Q - (P @ R.T + t); e = np.linalg.norm(res, axis=1)
stats = dict(n_pairs=int(ok.sum()), n_est=len(est), rmse=float(np.sqrt((e ** 2).mean())), mean=float(e.mean()), median=float(np.median(e)),
             max=float(e.max()), p95=float(np.percentile(e, 95)), rmse_xy=float(np.sqrt((res[:, :2] ** 2).sum(1).mean())), rmse_z=float(np.sqrt((res[:, 2] ** 2).mean())),
             yaw_deg=float(np.degrees(np.arctan2(R[1, 0], R[0, 0]))), crs="EPSG:5186 shifted", x_off=X_OFF, y_off=Y_OFF)
json.dump(dict(T_5186_world=T.tolist(), x_off=X_OFF, y_off=Y_OFF, crs="EPSG:5186", note="p_5186 = T @ p_world + (x_off, y_off, 0)"), open(f"{a.out}/T_5186_world.json", "w"), indent=1)
json.dump(stats, open(f"{a.out}/align_stats.json", "w"), indent=1)
print("정렬: pairs %d  RMSE %.3f m (xy %.3f, z %.3f)  median %.3f  p95 %.3f  max %.3f" % (stats["n_pairs"], stats["rmse"], stats["rmse_xy"], stats["rmse_z"], stats["median"], stats["p95"], stats["max"]))
# --- 2) 궤적을 5186 으로
Rw = Rot.from_quat(est[:, 4:8]); pw = est[:, 1:4] @ R.T + t; qw = (Rot.from_matrix(R) * Rw).as_quat()
np.savetxt(f"{a.out}/traj_5186.tum", np.c_[est[:, 0], pw, qw], fmt="%.6f %.4f %.4f %.4f %.7f %.7f %.7f %.7f")
# --- 3) raw 스캔 누적 (점별 시각 보간 deskew, 8 구간)
tt = est[:, 0]; slerp = Slerp(tt, Rot.from_matrix(R) * Rw)
def pose(ts):
    ts = np.clip(ts, tt[0], tt[-1]); p = np.c_[[np.interp(ts, tt, pw[:, k]) for k in range(3)]].T; return p, slerp(ts)
fs = sorted(glob.glob(f"{a.scans}/*.npy")); ts_all = np.array([int(os.path.basename(f)[:-4]) for f in fs]) * 1e-9
t0 = tt[0] if a.t0 is None else a.t0; t1 = tt[-1] if a.t1 is None else a.t1
sel = np.nonzero((ts_all >= t0) & (ts_all <= t1))[0][::a.every]
print(f"스캔 {len(sel)} 개 ({t0:.1f}..{t1:.1f}), every {a.every}")
# GLIM 은 점 시각 최소값(-0.049)만큼 프레임 stamp 를 앞당기므로 궤적 시각 = 스캔 시작; 점 시각은 그대로 더하면 됨 (t_point = stamp_hdr + t_rel)
def vox_reduce(P, I, vox):
    key = np.floor(P / vox).astype(np.int64); _, u = np.unique(key, axis=0, return_index=True); return P[u], I[u]
acc_P, acc_I, chunks, ichunks = [], [], [], []
vox = a.voxel; BLOCK = 400
for n, i in enumerate(sel):
    pts = np.load(fs[i]); r = np.linalg.norm(pts[:, :3], axis=1); pts = pts[(r > a.rmin) & (r < a.rmax)]
    if len(pts) == 0: continue
    tp = ts_all[i] + pts[:, 4].astype(np.float64)
    edges = np.linspace(tp.min(), tp.max() + 1e-6, 9); b = np.clip(np.searchsorted(edges, tp, side="right") - 1, 0, 7)
    pc, rc = pose(0.5 * (edges[:-1] + edges[1:])); out = np.empty((len(pts), 3))
    for k in range(8):
        m = b == k; out[m] = rc[k].apply(pts[m, :3].astype(np.float64)) + pc[k]
    chunks.append(out); ichunks.append(pts[:, 3])
    if len(chunks) >= BLOCK or n == len(sel) - 1:
        P, I = np.concatenate(chunks), np.concatenate(ichunks); chunks, ichunks = [], []
        if vox > 0: P, I = vox_reduce(P, I, vox)
        acc_P.append(P); acc_I.append(I); print(f"  {n+1}/{len(sel)} 누적 점 {sum(len(x) for x in acc_P):,}", flush=True)
P = np.concatenate(acc_P); I = np.concatenate(acc_I)
if vox > 0: P, I = vox_reduce(P, I, vox)
print(f"점 {len(P):,} (voxel {vox} m)")
h = laspy.LasHeader(point_format=1, version="1.4"); h.offsets = [X_OFF, Y_OFF, 0.0]; h.scales = [0.001, 0.001, 0.001]
las = laspy.LasData(h); las.x = P[:, 0] + X_OFF; las.y = P[:, 1] + Y_OFF; las.z = P[:, 2]; las.intensity = np.clip(I, 0, 65535).astype(np.uint16)
las.write(f"{a.out}/map_5186.las"); print("wrote", f"{a.out}/map_5186.las")
