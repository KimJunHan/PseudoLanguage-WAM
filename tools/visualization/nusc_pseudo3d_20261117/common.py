# 수정(2026-11-17): 새 파일 — nuScenes 학생(LaQ-AD) "모델 3D 추정" vs 실제 센서(LiDAR·레이더) 비교 공용 함수.
#   학생은 LiDAR/레이더 데이터를 만들지 않는다. 여기서는 학생이 카메라(+언어 토큰)로 낸 3D 추정(상자 중심·크기·속도·지도)을
#   실제 센서 측정과 같은 좌표계(키프레임 LIDAR_TOP 좌표계)에 놓고 비교만 한다.
#   좌표계: 키프레임 LIDAR_TOP (x 오른쪽, y 앞, z 위). 상자 = [x, y, z(중심), l, w, h, yaw, vx, vy, ...] (info gt_boxes·결과 boxes_3d 동일 규약).
import os
import numpy as np
from pyquaternion import Quaternion

ROOT = "/home1/irteam/data-vol1/src/HiP-AD_refactor"
DATAROOT = os.path.join(ROOT, "data/nuscenes")
INFO_VAL = os.path.join(ROOT, "data/infos/nuscenes_infos_val.pkl")
DET_CLASSES = ['car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier',
               'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone']
RADARS = ["RADAR_FRONT", "RADAR_FRONT_LEFT", "RADAR_FRONT_RIGHT", "RADAR_BACK_LEFT", "RADAR_BACK_RIGHT"]
FRONT_CAMS = ["CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT"]


def rt(q, t):
    T = np.eye(4)
    T[:3, :3] = Quaternion(q).rotation_matrix
    T[:3, 3] = t
    return T


def lidar_from_global(info):
    """global → 키프레임 LIDAR_TOP 4×4."""
    l2e = rt(info["lidar2ego_rotation"], info["lidar2ego_translation"])
    e2g = rt(info["ego2global_rotation"], info["ego2global_translation"])
    return np.linalg.inv(e2g @ l2e)


def load_lidar_keyframe(info):
    """키프레임 LiDAR 점 (N, 4) [x, y, z, intensity] (LIDAR_TOP 좌표계)."""
    p = os.path.join(DATAROOT, "samples", info["lidar_path"].split("samples/", 1)[1])
    return np.fromfile(p, dtype=np.float32).reshape(-1, 5)[:, :4]


def load_lidar_multisweep(nusc, info, nsweeps=11):
    """키프레임 + 과거 sweep(합 nsweeps) LiDAR 점 (N, 3), 자차 운동 보정(각 sweep 의 자차 자세로 global 경유)."""
    from nuscenes.utils.data_classes import LidarPointCloud
    sample = nusc.get("sample", info["token"])
    pc, _ = LidarPointCloud.from_file_multisweep(nusc, sample, "LIDAR_TOP", "LIDAR_TOP", nsweeps=nsweeps)
    return pc.points[:3].T


def _sd_to_lidar(nusc, sd, T_lidar_from_global):
    cs = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
    ep = nusc.get("ego_pose", sd["ego_pose_token"])
    return T_lidar_from_global @ rt(ep["rotation"], ep["translation"]) @ rt(cs["rotation"], cs["translation"])


def load_radar(nusc, info, nsweeps=1, channels=RADARS):
    """5 레이더(키프레임 + 과거 nsweeps-1) 점을 키프레임 LIDAR_TOP 좌표계로.

    반환 dict: xy (N,2), v (N,2) = 자차 운동 보정 속도(vx_comp, vy_comp; nuScenes 정의상 지름 방향 성분)를
    LIDAR_TOP 좌표계로 회전, origin (N,2) = 그 점을 잰 레이더 센서 위치, dt (N,) = 키프레임과의 시간차(s, 음수=과거),
    key (N,) bool = 키프레임 sweep 여부.
    devkit RadarPointCloud 기본 필터(무효 상태 제외 등)를 그대로 쓴다.
    주의: devkit from_file_multisweep 는 속도 열을 회전하지 않으므로 여기서 직접 회전한다.
    """
    from nuscenes.utils.data_classes import RadarPointCloud
    T = lidar_from_global(info)
    sample = nusc.get("sample", info["token"])
    t0 = info["timestamp"] * 1e-6
    xs, vs, os_, dts, keys = [], [], [], [], []
    for ch in channels:
        sd = nusc.get("sample_data", sample["data"][ch])
        for k in range(nsweeps):
            pc = RadarPointCloud.from_file(os.path.join(DATAROOT, sd["filename"]))
            M = _sd_to_lidar(nusc, sd, T)
            P = pc.points
            if P.shape[1]:
                xyz = (M[:3, :3] @ P[:3] + M[:3, 3:4]).T
                v = np.concatenate([P[8:10], np.zeros((1, P.shape[1]))], 0)
                v = (M[:3, :3] @ v).T
                xs.append(xyz[:, :2]); vs.append(v[:, :2])
                os_.append(np.repeat(M[:2, 3][None], P.shape[1], 0))
                dts.append(np.full(P.shape[1], sd["timestamp"] * 1e-6 - t0))
                keys.append(np.full(P.shape[1], k == 0))
            if sd["prev"] == "":
                break
            sd = nusc.get("sample_data", sd["prev"])
    if not xs:
        z = np.zeros((0, 2))
        return dict(xy=z, v=z, origin=z, dt=np.zeros(0), key=np.zeros(0, bool))
    return dict(xy=np.concatenate(xs), v=np.concatenate(vs), origin=np.concatenate(os_),
                dt=np.concatenate(dts), key=np.concatenate(keys))


def points_in_box(pts, box, margin=0.0, use_z=True):
    """pts (N,>=2or3) 가 상자 [x,y,z,l,w,h,yaw] 안인지. margin(m) 만큼 l·w·h 를 양쪽으로 넓힌다."""
    d = pts[:, :2] - box[None, :2]
    c, s = np.cos(box[6]), np.sin(box[6])
    lx = d[:, 0] * c + d[:, 1] * s      # 상자 진행(l) 축
    ly = -d[:, 0] * s + d[:, 1] * c     # 폭(w) 축
    m = (np.abs(lx) <= box[3] / 2 + margin) & (np.abs(ly) <= box[4] / 2 + margin)
    if use_z and pts.shape[1] >= 3:
        m &= np.abs(pts[:, 2] - box[2]) <= box[5] / 2 + margin
    return m


def box_corners_bev(b):
    x, y, l, w, yaw = b[0], b[1], b[3], b[4], b[6]
    c, s = np.cos(yaw), np.sin(yaw)
    loc = np.array([[l / 2, w / 2], [l / 2, -w / 2], [-l / 2, -w / 2], [-l / 2, w / 2], [l / 2, w / 2]])
    return loc @ np.array([[c, s], [-s, c]]) + [x, y]


def box_corners_3d(b):
    """(8,3) 꼭짓점: 0-3 아래면, 4-7 윗면."""
    x, y, z, l, w, h, yaw = b[:7]
    c, s = np.cos(yaw), np.sin(yaw)
    xs = np.array([1, 1, -1, -1, 1, 1, -1, -1]) * l / 2
    ys = np.array([1, -1, -1, 1, 1, -1, -1, 1]) * w / 2
    zs = np.array([-1, -1, -1, -1, 1, 1, 1, 1]) * h / 2
    return np.stack([xs * c - ys * s + x, xs * s + ys * c + y, zs + z], 1)


def lidar2cam(cam):
    """LIDAR_TOP → 카메라 4×4, 내부 행렬 K (3×3)."""
    c2l = np.eye(4)
    c2l[:3, :3] = np.asarray(cam["sensor2lidar_rotation"])
    c2l[:3, 3] = cam["sensor2lidar_translation"]
    return np.linalg.inv(c2l), np.asarray(cam["cam_intrinsic"])


def cam_image_path(cam):
    return os.path.join(DATAROOT, "samples", cam["data_path"].split("samples/", 1)[1])


def load_infos():
    import pickle
    return pickle.load(open(INFO_VAL, "rb"))["infos"]


def load_results(path):
    """results.pkl → 표본별 dict(boxes (K,10) np, scores, labels, map: [(label, (P,2), score)])."""
    import pickle
    import torch
    raw = pickle.load(open(path, "rb"))
    out = []
    for r in raw:
        p = r["img_bbox"]
        f = (lambda t: t.cpu().numpy() if torch.is_tensor(t) else np.asarray(t))
        out.append(dict(boxes=f(p["boxes_3d"]).astype(np.float64), scores=f(p["scores_3d"]),
                        labels=f(p["labels_3d"]).astype(int),
                        maps=[(int(l), np.asarray(v), float(s)) for v, s, l in
                              zip(p.get("vectors", []), p.get("scores", []), p.get("labels", []))]))
    return out


def weather_of(desc):
    d = desc.lower()
    return "Night" if "night" in d else ("Rain" if "rain" in d else "Day")


def match_preds(gt_boxes, gt_labels, pr_boxes, pr_labels, pr_scores, thr=2.0):
    """같은 클래스, BEV 중심 거리 ≤ thr, 점수 내림차순 탐욕 매칭(nuScenes 검출 평가의 매칭 규칙과 같은 방식).
    반환: gt 색인 → pred 색인 dict."""
    order = np.argsort(-pr_scores)
    taken = np.zeros(len(gt_boxes), bool)
    m = {}
    for j in order:
        same = (gt_labels == pr_labels[j]) & ~taken
        if not same.any():
            continue
        d = np.linalg.norm(gt_boxes[:, :2] - pr_boxes[j, :2], axis=1)
        d[~same] = np.inf
        i = int(np.argmin(d))
        if d[i] <= thr:
            taken[i] = True
            m[i] = j
    return m
