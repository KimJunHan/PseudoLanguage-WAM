"""HiP-AD(Bench2Drive) 프레임 info pkl 생성 — 지도 외에 필요한 것 중 ego pose/동역학/카메라 캘리브/명령을 궤적에서 만든다.
  sonata/slam/.venv/bin/python make_frame_infos.py TRAJ_5186.tum CAMS.npz CALIB.yaml OUT_DIR [--folder kookmin_20261117] [--hz 10] [--can can.npz] [--daylight 5]
(--daylight: 태양 고도 기준으로 야간 프레임 제외. 2026-11-17 bag 은 18:00 이후 야간이라 전부 제외됨 → 지도 전용, 프레임 GT 는 주간 bag 에서)
출력: OUT_DIR/<folder>_infos.pkl (B2D info 리스트), OUT_DIR/frames.json (extract_images.py 입력)
좌표 규약 (B2D 와 맞춤):
  world  = EPSG:5186 축약(x−199000, y−556000, z 타원체고), 오른손 ENU.  HiP-AD 는 target_point 를 R(−(ego_yaw−π/2))·(command_xy − ego_xy) 로
           lidar 프레임으로 바꾸므로 world 가 오른손 좌표계이고 ego_yaw 가 반시계 기준이면 맞는다 (ENU 그대로 사용).
  lidar  = B2D LiDAR 프레임 (x 오른쪽, y 앞, z 위) = velodyne(x 앞, y 왼쪽) 을 z 축 −90° 회전:  p_b2d = (−y_v, x_v, z_v)
  ego    = B2D ego (x 앞, y 왼쪽, z 위, 차량 중심).  lidar2ego 는 calib.LIDAR2EGO 상수(B2D 와 동일한 위치 가정: 라이다가 ego 의 (−0.39, 0, 1.84))
  cam2ego = lidar2ego @ inv(T_cam_lidar_b2d),  T_cam_lidar_b2d = T_cam_velo @ inv(R_b2d_velo)
비어 있는 것(별도 auto labeling 필요): gt_boxes/gt_names/gt_ids/num_points (빈 배열), 신호등.  command 는 궤적 30 m 앞 yaw 변화로 추정(LEFT/RIGHT/LANEFOLLOW)."""
import sys, os, json, pickle, argparse, yaml, numpy as np
from scipy.spatial.transform import Rotation as Rot, Slerp
sys.path.insert(0, "/workspace/sv"); from calib import LIDAR2EGO      # B2D 상수 (lidar → ego)
ap = argparse.ArgumentParser(); ap.add_argument("traj"); ap.add_argument("cams"); ap.add_argument("calib"); ap.add_argument("out")
ap.add_argument("--folder", default="kookmin_20261117"); ap.add_argument("--daylight", type=float, default=None, help="태양 고도(deg) 가 이 값 이상인 프레임만 (예: 5). 야간 영상은 GT 라벨링에서 제외")
ap.add_argument("--lat", type=float, default=37.6118); ap.add_argument("--lon", type=float, default=126.9952); ap.add_argument("--hz", type=float, default=10.0); ap.add_argument("--can"); ap.add_argument("--town", default="Kookmin")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
est = np.loadtxt(a.traj); tt = est[:, 0]; pw = est[:, 1:4]; Rw = Rot.from_quat(est[:, 4:8]); slerp = Slerp(tt, Rw)   # world ← velodyne
R_b2d_velo = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], float)        # p_b2d = R @ p_velo
cal = yaml.safe_load(open(a.calib)); cams = cal["cameras"]
def b2d_name(yaw):
    yaw = (yaw + 180) % 360 - 180
    return {0: "CAM_FRONT", 55: "CAM_FRONT_LEFT", -55: "CAM_FRONT_RIGHT", 180: "CAM_BACK", 110: "CAM_BACK_LEFT", -110: "CAM_BACK_RIGHT"}[min((0, 55, -55, 180, 110, -110), key=lambda c: min(abs(yaw - c), 360 - abs(yaw - c)))]
cam_map = {c: b2d_name(float(v["viewing_direction_deg"]["yaw"])) for c, v in cams.items()}     # calib 의 yaw(0 앞, +왼쪽) 로 B2D 카메라 이름 결정
sensors_static = {}
for c, v in cams.items():
    T_cam_velo = np.array(v["T_cam_lidar"], float); T_cam_b2d = T_cam_velo @ np.linalg.inv(np.block([[R_b2d_velo, np.zeros((3, 1))], [np.zeros((1, 3)), np.ones((1, 1))]]))
    cam2ego = LIDAR2EGO @ np.linalg.inv(T_cam_b2d)
    K = np.array(v["camera_matrix"], float).reshape(3, 3)
    sensors_static[cam_map[c]] = dict(cam2ego=cam2ego, intrinsic=K, src=c, width=v["image_width"], height=v["image_height"], distortion=v.get("distortion"))
# 10 Hz 프레임 표: cam0 stamp 중 격자에 가장 가까운 것
cz = np.load(a.cams); cam0 = cz["cam0"] * 1e-9; grid = np.arange(max(tt[0], cam0[0]), min(tt[-1], cam0[-1]), 1.0 / a.hz)
j = np.clip(np.searchsorted(cam0, grid), 1, len(cam0) - 1); j = np.where(np.abs(cam0[j] - grid) < np.abs(cam0[j - 1] - grid), j, j - 1)
t_frames = cam0[j]; ok = np.abs(t_frames - grid) < 0.03; t_frames = t_frames[ok]
def sun_elev(t_unix, lat, lon):
    """태양 고도(deg), NOAA 근사 (±0.5°)"""
    d = t_unix / 86400.0 - 10957.5; g = np.radians((357.529 + 0.98560028 * d) % 360); q = (280.459 + 0.98564736 * d) % 360
    L = np.radians((q + 1.915 * np.sin(g) + 0.020 * np.sin(2 * g)) % 360); e = np.radians(23.439 - 0.00000036 * d)
    ra = np.arctan2(np.cos(e) * np.sin(L), np.cos(L)); dec = np.arcsin(np.sin(e) * np.sin(L))
    gmst = (18.697374558 + 24.06570982441908 * d) % 24; ha = np.radians(gmst * 15 + lon) - ra
    return np.degrees(np.arcsin(np.sin(np.radians(lat)) * np.sin(dec) + np.cos(np.radians(lat)) * np.cos(dec) * np.cos(ha)))
if a.daylight is not None:
    el = sun_elev(t_frames, a.lat, a.lon); keep = el >= a.daylight
    print(f"태양 고도 {el.min():.1f}..{el.max():.1f}° → 주간 프레임 {keep.sum()}/{len(keep)} (기준 ≥{a.daylight}°)"); t_frames = t_frames[keep]
if len(t_frames) == 0: print("프레임 없음 — 종료"); sys.exit(0)
cam_stamps = {}
for c in cams:
    s = cz[c] * 1e-9; k = np.clip(np.searchsorted(s, t_frames), 1, len(s) - 1); k = np.where(np.abs(s[k] - t_frames) < np.abs(s[k - 1] - t_frames), k, k - 1); cam_stamps[c] = s[k]
def pose(ts):
    ts = np.clip(ts, tt[0], tt[-1]); return np.c_[[np.interp(ts, tt, pw[:, k]) for k in range(3)]].T, slerp(ts)
P, R = pose(t_frames); Rm = R.as_matrix()                              # world ← velodyne
can = np.load(a.can) if a.can else None
infos = []; N = len(t_frames)
def T(Rm, t): M = np.eye(4); M[:3, :3] = Rm; M[:3, 3] = t; return M
for i in range(N):
    T_w_velo = T(Rm[i], P[i]); T_w_lidar = T_w_velo @ T(R_b2d_velo.T, np.zeros(3))          # world ← b2d lidar
    T_w_ego = T_w_lidar @ np.linalg.inv(LIDAR2EGO); world2ego = np.linalg.inv(T_w_ego); world2lidar = np.linalg.inv(T_w_lidar)
    yaw = np.arctan2(T_w_ego[1, 0], T_w_ego[0, 0])
    # 동역학 (ego 프레임): 위치 차분
    i0, i1 = max(i - 1, 0), min(i + 1, N - 1); dt = t_frames[i1] - t_frames[i0] or 1e-3
    v_w = (P[i1] - P[i0]) / dt; v_e = T_w_ego[:3, :3].T @ v_w
    a_w = ((P[i1] - P[i]) / max(t_frames[i1] - t_frames[i], 1e-3) - (P[i] - P[i0]) / max(t_frames[i] - t_frames[i0], 1e-3)) / (dt / 2) if 0 < i < N - 1 else np.zeros(3)
    yaw0 = np.arctan2(Rm[i0][1, 0], Rm[i0][0, 0]); yaw1 = np.arctan2(Rm[i1][1, 0], Rm[i1][0, 0]); yaw_rate = (np.arctan2(np.sin(yaw1 - yaw0), np.cos(yaw1 - yaw0))) / dt
    # 명령: 30 m 앞 지점(ego 좌표)과 그 지점까지 yaw 변화
    d = np.linalg.norm(np.diff(P[i:, :2], axis=0), axis=1).cumsum() if i < N - 1 else np.zeros(0)
    k30 = i + int(np.searchsorted(d, 30.0)) + 1 if len(d) else i; k30 = min(k30, N - 1)
    far_w = P[k30]; near_w = P[min(i + int(np.searchsorted(d, 15.0)) + 1, N - 1)] if len(d) else P[i]
    dyaw = np.degrees(np.arctan2(np.sin(np.arctan2(Rm[k30][1, 0], Rm[k30][0, 0]) - yaw), np.cos(np.arctan2(Rm[k30][1, 0], Rm[k30][0, 0]) - yaw)))
    cmd = 1 if dyaw > 30 else (2 if dyaw < -30 else 4)
    sensors = {n: dict(cam2ego=s["cam2ego"], intrinsic=s["intrinsic"], world2cam=np.linalg.inv(T_w_ego @ s["cam2ego"]),
                       data_path=f"{a.folder}/camera/rgb_{n.lower().replace('cam_', '')}/{i:05d}.jpg") for n, s in sensors_static.items()}
    sensors["LIDAR_TOP"] = dict(lidar2ego=LIDAR2EGO, world2lidar=world2lidar)
    info = dict(folder=a.folder, frame_idx=i, town_name=a.town, timestamp_unix=float(t_frames[i]),
                ego_translation=T_w_ego[:3, 3], ego_yaw=float(yaw), ego_rotation=Rot.from_matrix(T_w_ego[:3, :3]).as_quat(), world2ego=world2ego,
                ego_vel=v_e.astype(np.float32), ego_accel=(T_w_ego[:3, :3].T @ a_w).astype(np.float32), ego_rotation_rate=np.array([0, 0, yaw_rate], np.float32),
                ego_size=np.array([4.9, 1.86, 1.45], np.float32), sensors=sensors,
                command_near=cmd, command_near_xy=near_w[:2].astype(np.float32), command_far=cmd, command_far_xy=far_w[:2].astype(np.float32),   # 월드 xy (HiP-AD 가 ego_translation·ego_yaw 로 lidar 프레임으로 변환)
                steer=0.0, throttle=0.0, brake=0.0,
                gt_boxes=np.zeros((0, 9), np.float32), gt_names=np.array([], dtype=object), gt_ids=np.zeros(0, np.int64), num_points=np.zeros(0, np.int64),
                npc2world=np.zeros((0, 4, 4), np.float32))
    if can is not None and "can_control" in can.files:                  # (t, steer?, throttle?, brake?) — 열 의미는 extract.py 참고 (TODO 확인)
        cc = can["can_control"]; k = np.clip(np.searchsorted(cc[:, 0], t_frames[i]), 0, len(cc) - 1); info["can_control_raw"] = cc[k, 1:].astype(np.float32)
    infos.append(info)
pickle.dump(infos, open(f"{a.out}/{a.folder}_infos.pkl", "wb"))
json.dump(dict(folder=a.folder, cams={c: cam_map[c] for c in cams}, frame_idx=list(range(N)), cam_stamps={c: cam_stamps[c].tolist() for c in cams}), open(f"{a.out}/frames.json", "w"))
print(f"frames {N} ({a.hz} Hz, {t_frames[0]:.1f}..{t_frames[-1]:.1f})  cams {cam_map}  → {a.out}/{a.folder}_infos.pkl")
